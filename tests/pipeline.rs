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

fn alpha_bytes(bytes:&[u8],format:PortableFormat,precision:Precision,width:usize)->Vec<u8>{
    let _=(format,precision,width);
    let marker=b"ENDHDR\n";let start=bytes.windows(marker.len()).position(|w|w==marker).unwrap()+marker.len();
    let bps=if precision==Precision::U8{1}else{2};let mut out=Vec::new();let mut i=start;
    while i<bytes.len(){let a_off=i+3*bps;out.extend_from_slice(&bytes[a_off..a_off+bps]);i+=4*bps;}
    out
}

#[test]fn dither_off_is_byte_identical_to_encode(){
    let image=pattern(11,9);
    let engine=ColorEngine::new(RenderConfig{precision:Precision::U16,..Default::default()}).unwrap();
    for format in[PortableFormat::Ppm,PortableFormat::Pam]{
        assert_eq!(engine.encode(&image,format).unwrap(),engine.encode_dithered(&image,format).unwrap());
        assert_eq!(engine.encode(&image,format).unwrap(),engine.encode_with(&image,format,colorpipe::DitherMode::Off).unwrap());
    }
}

#[test]fn dither_worker_count_never_changes_bytes(){
    let image=pattern(37,29);
    let mut reference=None;
    for workers in[1,2,3,5,8]{
        let config=RenderConfig{tile_width:9,tile_height:7,workers,precision:Precision::U8,dither:colorpipe::DitherMode::FloydSteinberg,..Default::default()};
        let engine=ColorEngine::new(config).unwrap();
        let bytes=engine.encode_dithered(&image,PortableFormat::Pam).unwrap();
        let tiled=engine.encode_tiled(&image,PortableFormat::Pam,FailureSchedule::default()).unwrap();
        assert_eq!(bytes,tiled,"worker {workers}");
        match &reference{None=>reference=Some(bytes),Some(r)=>assert_eq!(r,&bytes,"worker {workers}")}
    }
}

#[test]fn dither_tiled_matches_whole_image_scan(){
    let image=pattern(19,13);
    let scalar=colorpipe::dither::quantize_rgb(&image,Precision::U16,colorpipe::DitherMode::FloydSteinberg).unwrap();
    for(tw,th)in[(3,2),(5,4),(7,5),(1,1)]{
        let tiled=colorpipe::dither::quantize_rgb_tiled(&image,Precision::U16,colorpipe::DitherMode::FloydSteinberg,tw,th,4,FailureSchedule::default()).unwrap();
        assert_eq!(tiled,scalar);
    }
}

#[test]
fn dither_leaves_alpha_untouched(){
    let image=pattern(13,11);
    let engine=ColorEngine::new(RenderConfig{precision:Precision::U8,..Default::default()}).unwrap();
    let plain=engine.encode_dithered(&image,PortableFormat::Pam).unwrap();
    let dithered=engine.encode_with(&image,PortableFormat::Pam,colorpipe::DitherMode::FloydSteinberg).unwrap();
    assert_eq!(alpha_bytes(&plain,PortableFormat::Pam,Precision::U8,13),alpha_bytes(&dithered,PortableFormat::Pam,Precision::U8,13));
}

#[test]
fn dithered_failure_is_discarded_and_retry_clean(){
    let image=pattern(10,8);
    let config=RenderConfig{tile_width:3,tile_height:3,workers:4,precision:Precision::U16,dither:colorpipe::DitherMode::FloydSteinberg,..Default::default()};
    let engine=ColorEngine::new(config).unwrap();
    let clean=engine.encode_tiled(&image,PortableFormat::Pam,FailureSchedule::default()).unwrap();
    let failed=engine.encode_tiled(&image,PortableFormat::Pam,FailureSchedule{fail_before_tiles:vec![2,5]});
    assert!(failed.is_err());
    let retry=engine.encode_tiled(&image,PortableFormat::Pam,FailureSchedule::default()).unwrap();
    assert_eq!(retry,clean);
}

#[test]fn dither_config_round_trips_and_v2_legacy_stays_v2(){
    let config=RenderConfig{tile_width:11,tile_height:9,halo:2,dither:colorpipe::DitherMode::FloydSteinberg,..Default::default()};
    let encoded=config.encode_v2().unwrap();
    assert_eq!(encoded[4],3);
    assert_eq!(RenderConfig::decode(&encoded,4096).unwrap(),config);
    let off=RenderConfig{dither:colorpipe::DitherMode::Off,..config.clone()};
    let historical=off.encode_v2().unwrap();
    assert_eq!(historical[4],2);
    assert_eq!(RenderConfig::decode(&historical,4096).unwrap(),off);
    assert_eq!(historical,off.encode_v2_legacy().unwrap());
}
