use std::sync::Arc;
use colorpipe::codec::{decode_portable,PortableFormat};
use colorpipe::color::{ColorProfile,GamutMap};
use colorpipe::composite::{BlendMode,Layer};
use colorpipe::config::{encode_v1_legacy,Precision,RenderConfig};
use colorpipe::pixel::{AlphaMode,Image,Rgba};
use colorpipe::reference::{blur_whole_frame,max_abs_error};
use colorpipe::tile::{BorderMode,BoxBlur,FailureSchedule,IdentityKernel};
use colorpipe::ColorEngine;

fn pattern(width:usize,height:usize)->Image{let mut p=Vec::new();for y in 0..height{for x in 0..width{p.push(Rgba::new(((x*17+y*3)%31)as f32/30.0,((x*5+y*11)%29)as f32/28.0,((x+y*7)%23)as f32/22.0,((x*2+y*3)%10)as f32/9.0));}}Image::from_pixels(width,height,p).unwrap()}

#[test]fn tiled_blur_matches_independent_whole_frame(){let image=pattern(19,13);for border in[BorderMode::Clamp,BorderMode::Mirror,BorderMode::Transparent]{let config=RenderConfig{tile_width:7,tile_height:5,halo:2,workers:3,border,..Default::default()};let engine=ColorEngine::new(config).unwrap();let(tiled,_)=engine.render_kernel(&image,Arc::new(BoxBlur{radius:2}),FailureSchedule::default()).unwrap();let full=blur_whole_frame(&image,2,border).unwrap();assert!(max_abs_error(&tiled,&full).unwrap()<1e-6);}}

#[test]fn color_composite_tile_encode_flow(){let fg=pattern(8,6);let bg=Image::new(12,9,Rgba::new(0.1,0.2,0.3,1.0)).unwrap();let layers=vec![Layer{image:bg,profile:ColorProfile::srgb(),alpha_mode:AlphaMode::Straight,opacity:1.0,blend:BlendMode::Normal,offset_x:0,offset_y:0},Layer{image:fg,profile:ColorProfile::display_p3(),alpha_mode:AlphaMode::Straight,opacity:0.75,blend:BlendMode::Screen,offset_x:2,offset_y:1}];let config=RenderConfig{precision:Precision::U16,tile_width:5,tile_height:4,halo:0,workers:2,gamut_map:GamutMap::PreserveLuma,..Default::default()};let engine=ColorEngine::new(config).unwrap();let composed=engine.composite(12,9,&layers).unwrap();let(rendered,receipt)=engine.render_kernel(&composed,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();let bytes=engine.encode(&rendered,PortableFormat::Pam).unwrap();let(decoded,_,precision)=decode_portable(&bytes,200).unwrap();assert_eq!(precision,Precision::U16);assert_eq!(decoded.width(),12);assert_eq!(receipt.committed_tiles.len(),receipt.tile_count);assert!(max_abs_error(&rendered,&decoded).unwrap()<2e-5);}

#[test]fn legacy_config_is_accepted_and_reemitted_as_v2(){let config=RenderConfig{tile_width:11,tile_height:9,halo:2,..Default::default()};let old=encode_v1_legacy(&config).unwrap();let decoded=RenderConfig::decode(&old,4096).unwrap();let new=decoded.encode_v2().unwrap();assert_eq!(new[4],2);assert_eq!(RenderConfig::decode(&new,4096).unwrap(),decoded);}

#[test]fn worker_failure_never_returns_a_partial_image(){let image=pattern(10,10);let engine=ColorEngine::new(RenderConfig{tile_width:4,tile_height:4,workers:4,..Default::default()}).unwrap();let result=engine.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule{fail_before_tiles:vec![3]});assert!(result.is_err());}

#[test]fn resource_limit_applies_at_public_engine_entry(){let image=pattern(5,5);let engine=ColorEngine::new(RenderConfig{max_pixels:24,..Default::default()}).unwrap();assert!(engine.convert_source_to_working(&image).is_err());}

fn alpha_pattern(width:usize,height:usize)->Image{let mut p=Vec::new();for y in 0..height{for x in 0..width{let a=if(x+y)%4==0{0.0}else{0.25+0.5*((x+y)%2)as f32};p.push(Rgba::new(((x*13+y*7)%17)as f32/16.0,((x*5+y*11)%19)as f32/18.0,((x+y*3)%13)as f32/12.0,a));}}Image::from_pixels(width,height,p).unwrap()}

#[test]fn premultiplied_pipeline_matches_straight_reference_end_to_end(){
    use std::sync::Arc;
    use colorpipe::reference::max_abs_error;
    use colorpipe::tile::BoxBlur;
    let fg=alpha_pattern(8,6);
    let bg=Image::new(12,9,Rgba::new(0.1,0.2,0.3,1.0)).unwrap();
    // Layers independently declare their own representations.
    let layers=vec![
        Layer{image:bg.clone(),profile:ColorProfile::srgb(),alpha_mode:AlphaMode::Straight,opacity:1.0,blend:BlendMode::Normal,offset_x:0,offset_y:0},
        Layer{image:fg.to_premultiplied(),profile:ColorProfile::display_p3(),alpha_mode:AlphaMode::Premultiplied,opacity:0.8,blend:BlendMode::Screen,offset_x:2,offset_y:1},
    ];
    let straight_layers=vec![
        Layer{image:bg,profile:ColorProfile::srgb(),alpha_mode:AlphaMode::Straight,opacity:1.0,blend:BlendMode::Normal,offset_x:0,offset_y:0},
        Layer{image:fg.clone(),profile:ColorProfile::display_p3(),alpha_mode:AlphaMode::Straight,opacity:0.8,blend:BlendMode::Screen,offset_x:2,offset_y:1},
    ];
    let base=RenderConfig{precision:Precision::U16,tile_width:5,tile_height:4,halo:1,workers:2,gamut_map:GamutMap::PreserveLuma,..Default::default()};
    let premul_engine=ColorEngine::new(RenderConfig{alpha_mode:AlphaMode::Premultiplied,..base.clone()}).unwrap();
    let straight_engine=ColorEngine::new(base).unwrap();
    // The composite entry must return the configured representation, not straight.
    let composed=premul_engine.composite(12,9,&layers).unwrap();
    assert_eq!(composed.alpha_mode(),AlphaMode::Premultiplied);
    let reference_composed=straight_engine.composite(12,9,&straight_layers).unwrap();
    assert_eq!(reference_composed.alpha_mode(),AlphaMode::Straight);
    // Equivalence: viewed as straight, both composites are identical.
    assert!(max_abs_error(&composed,&reference_composed).unwrap()<1e-6);
    // Every alpha-zero pixel canonicalized to transparent black, in premul space.
    assert!(composed.pixels().iter().all(|p|p.a!=0.0||*p==Rgba::TRANSPARENT));
    // Tiles preserve the premultiplied declaration and stay reference-equivalent.
    let(rendered,_)=premul_engine.render_kernel(&composed,Arc::new(BoxBlur{radius:1}),FailureSchedule::default()).unwrap();
    assert_eq!(rendered.alpha_mode(),AlphaMode::Premultiplied);
    let(reference_rendered,_)=straight_engine.render_kernel(&reference_composed,Arc::new(BoxBlur{radius:1}),FailureSchedule::default()).unwrap();
    assert!(max_abs_error(&rendered,&reference_rendered).unwrap()<2e-6);
    // Encode applies alpha exactly once: premul and straight pipelines emit the same bytes.
    let bytes_premul=premul_engine.encode(&rendered,PortableFormat::Pam).unwrap();
    let bytes_straight=straight_engine.encode(&reference_rendered,PortableFormat::Pam).unwrap();
    assert_eq!(bytes_premul,bytes_straight);
    let(decoded,_,_)=decode_portable(&bytes_premul,200).unwrap();
    assert_eq!(decoded.alpha_mode(),AlphaMode::Straight);
    assert!(max_abs_error(&decoded,&reference_rendered).unwrap()<2e-5);
}

#[test]fn premultiplied_identity_tile_is_pixel_exact(){
    use std::sync::Arc;
    let image=alpha_pattern(7,5).to_premultiplied();
    let engine=ColorEngine::new(RenderConfig{alpha_mode:AlphaMode::Premultiplied,tile_width:3,tile_height:2,workers:3,..Default::default()}).unwrap();
    let(out,_)=engine.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();
    assert_eq!(out.alpha_mode(),AlphaMode::Premultiplied);
    assert_eq!(out,image);
}
