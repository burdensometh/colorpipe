use std::sync::Arc;
use colorpipe::codec::{decode_portable,PortableFormat};
use colorpipe::color::{ColorProfile,ColorTransform,GamutMap,TransferFn};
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

#[test]fn perceptual_compression_wires_linear_composite_to_srgb_pam(){
    let bg=Image::new(6,4,Rgba::new(0.1,0.2,0.3,1.0)).unwrap();
    let fg=Image::new(2,2,Rgba::new(1.0,0.0,0.0,1.0)).unwrap(); // Rec.2020 red: outside the sRGB gamut
    let layers=vec![
        Layer{image:bg,profile:ColorProfile::srgb(),alpha_mode:AlphaMode::Straight,opacity:1.0,blend:BlendMode::Normal,offset_x:0,offset_y:0},
        Layer{image:fg,profile:ColorProfile::rec2020(),alpha_mode:AlphaMode::Straight,opacity:1.0,blend:BlendMode::Normal,offset_x:2,offset_y:1},
    ];
    let config=RenderConfig{output:ColorProfile::srgb(),gamut_map:GamutMap::PerceptualCompress,precision:Precision::U16,..Default::default()};
    let engine=ColorEngine::new(config).unwrap();
    let converted=engine.composite_to_output(6,4,&layers).unwrap();
    for p in converted.pixels(){assert!([p.r,p.g,p.b,p.a].iter().all(|v|v.is_finite()&&(0.0..=1.0).contains(v)));}
    // In-gamut background survives the wired path component-wise.
    let corner=converted.get(0,0).unwrap();
    assert!((corner.r-0.1).abs()<1e-6&&(corner.g-0.2).abs()<1e-6&&(corner.b-0.3).abs()<1e-6);
    // The Rec.2020 red lands inside the sRGB gamut with its perceptual lightness preserved.
    let raw=ColorTransform::new(ColorProfile::rec2020(),ColorProfile::linear_srgb()).unwrap().matrix().mul_vec([1.0,0.0,0.0]);
    let expected=GamutMap::PerceptualCompress.map(raw);
    let red=converted.get(2,1).unwrap();
    let decoded=[red.r as f64,red.g as f64,red.b as f64].map(|v|TransferFn::Srgb.decode(v));
    let luma=|c:[f64;3]|0.2126*c[0]+0.7152*c[1]+0.0722*c[2];
    assert!(red.r>red.g&&red.r>=red.b);
    assert!((luma(decoded)-luma(expected)).abs()<1e-4);
    // The same wiring encodes to PAM bytes.
    let bytes=engine.composite_to_portable(6,4,&layers,PortableFormat::Pam).unwrap();
    let(decoded_image,format,precision)=decode_portable(&bytes,100).unwrap();
    assert_eq!(format,PortableFormat::Pam);
    assert_eq!(precision,Precision::U16);
    assert!(max_abs_error(&converted,&decoded_image).unwrap()<2e-5);
}

#[test]fn transparent_hidden_rgb_never_reaches_the_result(){
    let visible=[Rgba::new(0.4,0.5,0.6,0.5),Rgba::new(0.1,0.2,0.3,1.0),Rgba::new(0.2,0.9,0.1,0.25),Rgba::new(0.9,0.9,0.2,1.0)];
    let make=|hidden:[f32;3]|Image::from_pixels(3,2,vec![Rgba::new(hidden[0],hidden[1],hidden[2],0.0),visible[0],visible[1],Rgba::new(hidden[0]*0.5,hidden[1],hidden[2],0.0),visible[2],visible[3]]).unwrap();
    let a=make([0.9,0.1,0.8]);
    let b=make([0.0,0.0,0.0]);
    let config=RenderConfig{gamut_map:GamutMap::PerceptualCompress,tile_width:2,tile_height:1,workers:2,..Default::default()};
    let engine=ColorEngine::new(config).unwrap();
    // Conversion canonicalizes alpha-zero pixels on both entries.
    assert_eq!(engine.convert_source_to_working(&a).unwrap(),engine.convert_source_to_working(&b).unwrap());
    assert_eq!(engine.convert_working_to_output(&a).unwrap(),engine.convert_working_to_output(&b).unwrap());
    let(tiled_a,_)=engine.convert_working_to_output_tiled(&a).unwrap();
    let(tiled_b,_)=engine.convert_working_to_output_tiled(&b).unwrap();
    assert_eq!(tiled_a,tiled_b);
    assert_eq!(engine.encode(&tiled_a,PortableFormat::Pam).unwrap(),engine.encode(&tiled_b,PortableFormat::Pam).unwrap());
    // Linear compositing is likewise independent of hidden RGB.
    let layer=|image:Image|Layer{image,profile:ColorProfile::srgb(),alpha_mode:AlphaMode::Straight,opacity:0.8,blend:BlendMode::Normal,offset_x:0,offset_y:0};
    let bytes_a=engine.composite_to_portable(3,2,&[layer(a)],PortableFormat::Pam).unwrap();
    let bytes_b=engine.composite_to_portable(3,2,&[layer(b)],PortableFormat::Pam).unwrap();
    assert_eq!(bytes_a,bytes_b);
}

#[test]fn whole_image_and_tile_entries_encode_identical_bytes(){
    let mut pixels=Vec::new();
    for y in 0..9{for x in 0..12{
        let s=((x*7+y*13)%17)as f32/16.0;
        pixels.push(match(x+y)%5{
            0=>Rgba::new(1.6*s,0.35,-0.2,1.0),   // highlight outside the gamut
            1=>Rgba::new(0.9,0.8,0.1,0.0),        // transparent with hidden RGB
            2=>Rgba::new(-0.4,1.3,0.5*s,0.75),    // negative and super-white components
            3=>Rgba::new(0.2,0.4,0.8,0.5),
            _=>Rgba::new(2.5,2.5,2.5,1.0),        // achromatic highlight
        });
    }}
    let image=Image::from_pixels(12,9,pixels).unwrap();
    for border in[BorderMode::Clamp,BorderMode::Mirror,BorderMode::Transparent]{
        let config=RenderConfig{gamut_map:GamutMap::PerceptualCompress,tile_width:5,tile_height:4,halo:2,workers:3,border,precision:Precision::U16,..Default::default()};
        let engine=ColorEngine::new(config).unwrap();
        let whole=engine.convert_working_to_output(&image).unwrap();
        let(tiled,receipt)=engine.convert_working_to_output_tiled(&image).unwrap();
        assert_eq!(whole,tiled);
        assert_eq!(receipt.committed_tiles.len(),receipt.tile_count);
        let whole_bytes=engine.encode(&whole,PortableFormat::Pam).unwrap();
        assert_eq!(whole_bytes,engine.encode(&tiled,PortableFormat::Pam).unwrap());
        // Different tile geometry and worker count agree as well.
        let other=ColorEngine::new(RenderConfig{tile_width:12,tile_height:9,workers:1,..engine.config().clone()}).unwrap();
        let(tiled2,_)=other.convert_working_to_output_tiled(&image).unwrap();
        assert_eq!(whole_bytes,other.encode(&tiled2,PortableFormat::Pam).unwrap());
    }
}

#[test]fn premultiplied_entries_also_agree(){
    let pixels=vec![Rgba::new(0.4,0.3,0.2,0.5),Rgba::new(0.0,0.0,0.0,0.0),Rgba::new(0.9,0.9,0.9,1.0),Rgba::new(0.1,0.2,0.3,0.4),Rgba::new(0.5,0.0,0.5,0.5),Rgba::new(1.0,1.0,0.0,1.0)];
    let image=Image::from_pixels(3,2,pixels).unwrap();
    let config=RenderConfig{alpha_mode:AlphaMode::Premultiplied,gamut_map:GamutMap::PerceptualCompress,tile_width:2,tile_height:2,workers:2,..Default::default()};
    let engine=ColorEngine::new(config).unwrap();
    let whole=engine.convert_working_to_output(&image).unwrap();
    let(tiled,_)=engine.convert_working_to_output_tiled(&image).unwrap();
    assert_eq!(whole,tiled);
    assert_eq!(engine.encode(&whole,PortableFormat::Pam).unwrap(),engine.encode(&tiled,PortableFormat::Pam).unwrap());
}
