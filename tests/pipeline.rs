use std::sync::Arc;
use colorpipe::codec::{decode_portable,PortableFormat};
use colorpipe::color::{ColorProfile,GamutMap};
use colorpipe::composite::{BlendMode,Layer};
use colorpipe::config::{encode_v1_legacy,Precision,RenderConfig};
use colorpipe::pixel::{AlphaMode,Image,Rgba};
use colorpipe::reference::{blur_chain_whole_frame,blur_whole_frame,max_abs_error,staged_whole_frame};
use colorpipe::tile::{BorderMode,BoxBlur,ComposedFilter,FailureSchedule,IdentityKernel,Stage};
use colorpipe::Result;
use colorpipe::ColorEngine;

fn pattern(width:usize,height:usize)->Image{let mut p=Vec::new();for y in 0..height{for x in 0..width{p.push(Rgba::new(((x*17+y*3)%31)as f32/30.0,((x*5+y*11)%29)as f32/28.0,((x+y*7)%23)as f32/22.0,((x*2+y*3)%10)as f32/9.0));}}Image::from_pixels(width,height,p).unwrap()}

#[test]fn tiled_blur_matches_independent_whole_frame(){let image=pattern(19,13);for border in[BorderMode::Clamp,BorderMode::Mirror,BorderMode::Transparent]{let config=RenderConfig{tile_width:7,tile_height:5,halo:2,workers:3,border,..Default::default()};let engine=ColorEngine::new(config).unwrap();let(tiled,_)=engine.render_kernel(&image,Arc::new(BoxBlur{radius:2}),FailureSchedule::default()).unwrap();let full=blur_whole_frame(&image,2,border).unwrap();assert!(max_abs_error(&tiled,&full).unwrap()<1e-6);}}

#[test]fn color_composite_tile_encode_flow(){let fg=pattern(8,6);let bg=Image::new(12,9,Rgba::new(0.1,0.2,0.3,1.0)).unwrap();let layers=vec![Layer{image:bg,profile:ColorProfile::srgb(),alpha_mode:AlphaMode::Straight,opacity:1.0,blend:BlendMode::Normal,offset_x:0,offset_y:0},Layer{image:fg,profile:ColorProfile::display_p3(),alpha_mode:AlphaMode::Straight,opacity:0.75,blend:BlendMode::Screen,offset_x:2,offset_y:1}];let config=RenderConfig{precision:Precision::U16,tile_width:5,tile_height:4,halo:0,workers:2,gamut_map:GamutMap::PreserveLuma,..Default::default()};let engine=ColorEngine::new(config).unwrap();let composed=engine.composite(12,9,&layers).unwrap();let(rendered,receipt)=engine.render_kernel(&composed,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();let bytes=engine.encode(&rendered,PortableFormat::Pam).unwrap();let(decoded,_,precision)=decode_portable(&bytes,200).unwrap();assert_eq!(precision,Precision::U16);assert_eq!(decoded.width(),12);assert_eq!(receipt.committed_tiles.len(),receipt.tile_count);assert!(max_abs_error(&rendered,&decoded).unwrap()<2e-5);}

#[test]fn legacy_config_is_accepted_and_reemitted_as_v2(){let config=RenderConfig{tile_width:11,tile_height:9,halo:2,..Default::default()};let old=encode_v1_legacy(&config).unwrap();let decoded=RenderConfig::decode(&old,4096).unwrap();let new=decoded.encode_v2().unwrap();assert_eq!(new[4],2);assert_eq!(RenderConfig::decode(&new,4096).unwrap(),decoded);}

#[test]fn worker_failure_never_returns_a_partial_image(){let image=pattern(10,10);let engine=ColorEngine::new(RenderConfig{tile_width:4,tile_height:4,workers:4,..Default::default()}).unwrap();let result=engine.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule{fail_before_tiles:vec![3]});assert!(result.is_err());}

#[test]fn resource_limit_applies_at_public_engine_entry(){let image=pattern(5,5);let engine=ColorEngine::new(RenderConfig{max_pixels:24,..Default::default()}).unwrap();assert!(engine.convert_source_to_working(&image).is_err());}

fn composed_blur(radii:&[usize])->ComposedFilter{
    let stages:Vec<Arc<dyn Stage>>=radii.iter().map(|&r|Arc::new(BoxBlur{radius:r})as Arc<dyn Stage>).collect();
    ComposedFilter::new(stages).unwrap()
}

#[test]
fn composed_blur_matches_whole_frame_across_borders_and_nondivisible_tiles(){
    let image=pattern(19,13);
    let radii=[1,2,1];
    for border in[BorderMode::Clamp,BorderMode::Mirror,BorderMode::Transparent]{
        let halo=radii.iter().sum::<usize>();
        let engine=ColorEngine::new(RenderConfig{tile_width:7,tile_height:5,halo,workers:3,border,..Default::default()}).unwrap();
        let(tiled,receipt)=engine.render_filter(&image,composed_blur(&radii),FailureSchedule::default()).unwrap();
        let full=blur_chain_whole_frame(&image,&radii,border).unwrap();
        assert!(max_abs_error(&tiled,&full).unwrap()<1e-6);
        assert_eq!(receipt.committed_tiles.len(),receipt.tile_count);
    }
}

#[test]
fn composed_effective_halo_must_cover_the_sum_of_stage_radii(){
    // radius 2 + 2 = 4; a halo of 3 must be rejected before any tile runs.
    let image=pattern(11,9);
    let engine=ColorEngine::new(RenderConfig{tile_width:5,tile_height:4,halo:3,workers:2,..Default::default()}).unwrap();
    let result=engine.render_filter(&image,composed_blur(&[2,2]),FailureSchedule::default());
    assert!(result.is_err());
    let filter=composed_blur(&[1,2,0]);
    assert_eq!(filter.required_halo(),3);
    assert_eq!(filter.stage_input_halo(0),Some(3));
    assert_eq!(filter.stage_input_halo(1),Some(2));
}

#[test]
fn composed_stage_failure_publishes_nothing(){
    let image=pattern(11,9);
    let engine=ColorEngine::new(RenderConfig{tile_width:4,tile_height:3,halo:2,workers:3,..Default::default()}).unwrap();
    let filter=composed_blur(&[1,1]).with_stage_failures(vec![1]);
    assert!(engine.render_filter(&image,filter,FailureSchedule::default()).is_err());
}

struct DeclaredMirror;
impl Stage for DeclaredMirror{
    fn radius(&self)->usize{1}
    fn border(&self)->Option<BorderMode>{Some(BorderMode::Mirror)}
    fn apply(&self,sample:&dyn Fn(isize,isize)->Result<Rgba>,x:isize,y:isize)->Result<Rgba>{sample(x,y)}
}

#[test]
fn composed_mixed_border_is_rejected_before_render(){
    // A filter that declares Mirror cannot run under a Transparent plan.
    let image=pattern(8,6);
    let engine=ColorEngine::new(RenderConfig{tile_width:4,tile_height:3,halo:1,border:BorderMode::Transparent,..Default::default()}).unwrap();
    let filter=ComposedFilter::new(vec![Arc::new(DeclaredMirror) as Arc<dyn Stage>]).unwrap();
    assert!(engine.render_filter(&image,filter,FailureSchedule::default()).is_err());
}

#[test]
fn composed_whole_frame_oracle_agrees_with_chain_oracle(){
    let image=pattern(9,7);
    let radii=[1,1];
    for border in[BorderMode::Clamp,BorderMode::Mirror,BorderMode::Transparent]{
        let direct=staged_whole_frame(&image,&composed_blur(&radii),border).unwrap();
        let chain=blur_chain_whole_frame(&image,&radii,border).unwrap();
        assert!(max_abs_error(&direct,&chain).unwrap()<1e-6);
    }
}

#[test]
fn edge_tiles_publish_only_their_core(){
    let image=pattern(19,13);
    let radii=[1,2];
    let halo=3;
    let engine=ColorEngine::new(RenderConfig{tile_width:7,tile_height:5,halo,workers:2,..Default::default()}).unwrap();
    let(filtered,receipt)=engine.render_filter(&image,composed_blur(&radii),FailureSchedule::default()).unwrap();
    let full=blur_chain_whole_frame(&image,&radii,BorderMode::Clamp).unwrap();
    // Non-divisible right/bottom edge tiles are 5x3 and 7x3; their core is
    // published and must equal the whole-frame reference there too.
    assert_eq!(filtered.width(),19);
    assert_eq!(filtered.height(),13);
    assert_eq!(receipt.tile_count,(19usize.div_ceil(7))*(13usize.div_ceil(5)));
    assert_eq!(receipt.committed_tiles.len(),receipt.tile_count);
    assert!(max_abs_error(&filtered,&full).unwrap()<1e-6);
}
