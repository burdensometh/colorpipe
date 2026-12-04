use std::sync::Arc;
use colorpipe::codec::{decode_portable,PortableFormat};
use colorpipe::color::{ColorProfile,GamutMap};
use colorpipe::composite::{BlendMode,Layer};
use colorpipe::config::{encode_v1_legacy,Precision,RenderConfig};
use colorpipe::pixel::{AlphaMode,Image,Rgba};
use colorpipe::reference::{blur_whole_frame,max_abs_error};
use colorpipe::tile::{BorderMode,BoxBlur,FailureSchedule,IdentityKernel,Rect};
use colorpipe::Orientation;
use colorpipe::ColorEngine;

fn pattern(width:usize,height:usize)->Image{let mut p=Vec::new();for y in 0..height{for x in 0..width{p.push(Rgba::new(((x*17+y*3)%31)as f32/30.0,((x*5+y*11)%29)as f32/28.0,((x+y*7)%23)as f32/22.0,((x*2+y*3)%10)as f32/9.0));}}Image::from_pixels(width,height,p).unwrap()}

#[test]fn tiled_blur_matches_independent_whole_frame(){let image=pattern(19,13);for border in[BorderMode::Clamp,BorderMode::Mirror,BorderMode::Transparent]{let config=RenderConfig{tile_width:7,tile_height:5,halo:2,workers:3,border,..Default::default()};let engine=ColorEngine::new(config).unwrap();let(tiled,_)=engine.render_kernel(&image,Arc::new(BoxBlur{radius:2}),FailureSchedule::default()).unwrap();let full=blur_whole_frame(&image,2,border).unwrap();assert!(max_abs_error(&tiled,&full).unwrap()<1e-6);}}

#[test]fn color_composite_tile_encode_flow(){let fg=pattern(8,6);let bg=Image::new(12,9,Rgba::new(0.1,0.2,0.3,1.0)).unwrap();let layers=vec![Layer{image:bg,profile:ColorProfile::srgb(),alpha_mode:AlphaMode::Straight,opacity:1.0,blend:BlendMode::Normal,offset_x:0,offset_y:0},Layer{image:fg,profile:ColorProfile::display_p3(),alpha_mode:AlphaMode::Straight,opacity:0.75,blend:BlendMode::Screen,offset_x:2,offset_y:1}];let config=RenderConfig{precision:Precision::U16,tile_width:5,tile_height:4,halo:0,workers:2,gamut_map:GamutMap::PreserveLuma,..Default::default()};let engine=ColorEngine::new(config).unwrap();let composed=engine.composite(12,9,&layers).unwrap();let(rendered,receipt)=engine.render_kernel(&composed,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();let bytes=engine.encode(&rendered,PortableFormat::Pam).unwrap();let(decoded,_,precision)=decode_portable(&bytes,200).unwrap();assert_eq!(precision,Precision::U16);assert_eq!(decoded.width(),12);assert_eq!(receipt.committed_tiles.len(),receipt.tile_count);assert!(max_abs_error(&rendered,&decoded).unwrap()<2e-5);}

#[test]fn legacy_config_is_accepted_and_reemitted_as_v2(){let config=RenderConfig{tile_width:11,tile_height:9,halo:2,..Default::default()};let old=encode_v1_legacy(&config).unwrap();let decoded=RenderConfig::decode(&old,4096).unwrap();let new=decoded.encode_v2().unwrap();assert_eq!(new[4],2);assert_eq!(RenderConfig::decode(&new,4096).unwrap(),decoded);}

#[test]fn worker_failure_never_returns_a_partial_image(){let image=pattern(10,10);let engine=ColorEngine::new(RenderConfig{tile_width:4,tile_height:4,workers:4,..Default::default()}).unwrap();let result=engine.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule{fail_before_tiles:vec![3]});assert!(result.is_err());}

#[test]fn resource_limit_applies_at_public_engine_entry(){let image=pattern(5,5);let engine=ColorEngine::new(RenderConfig{max_pixels:24,..Default::default()}).unwrap();assert!(engine.convert_source_to_working(&image).is_err());}

fn pam_encoded(image:&Image)->Vec<u8>{let mut bytes=format!("P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL 65535\nTUPLTYPE RGB_ALPHA\nENDHDR\n",image.width(),image.height()).into_bytes();for p in image.pixels(){for v in[p.r,p.g,p.b,p.a]{bytes.extend_from_slice(&(((v.clamp(0.0,1.0)as f32*65535.0).round()as u16).to_be_bytes()));}}bytes}

#[test]fn oriented_decode_then_full_render_matches_rotate_then_render(){let bytes=pam_encoded(&pattern(5,4));let plain=ColorEngine::new(RenderConfig::default()).unwrap();let(stored,_)=plain.decode(&bytes).unwrap();let engine=ColorEngine::new(RenderConfig{orientation:Orientation::Rotate90,tile_width:3,tile_height:2,halo:1,workers:2,border:BorderMode::Mirror,..Default::default()}).unwrap();let(decoded,format)=engine.decode(&bytes).unwrap();assert_eq!(format,PortableFormat::Pam);assert_eq!((decoded.width(),decoded.height()),(4,5));assert_eq!(decoded.pixels(),stored.oriented(Orientation::Rotate90).unwrap().pixels());let(tiled,_)=engine.render_kernel(&decoded,Arc::new(BoxBlur{radius:1}),FailureSchedule::default()).unwrap();let(rotated_then_tiled,_)=engine.render_kernel(&stored.oriented(Orientation::Rotate90).unwrap(),Arc::new(BoxBlur{radius:1}),FailureSchedule::default()).unwrap();assert_eq!(tiled.pixels(),rotated_then_tiled.pixels());}

#[test]fn rotated_region_equals_full_then_crop_across_borders(){let stored=pattern(9,5);let oriented=stored.oriented(Orientation::Rotate90).unwrap();for border in[BorderMode::Clamp,BorderMode::Mirror,BorderMode::Transparent]{let engine=ColorEngine::new(RenderConfig{tile_width:4,tile_height:3,halo:2,workers:3,border,..Default::default()}).unwrap();let(full,_)=engine.render_kernel(&oriented,Arc::new(BoxBlur{radius:2}),FailureSchedule::default()).unwrap();let region=Rect{x:1,y:2,width:3,height:4};let(part,_)=engine.render_kernel_region(&oriented,region,Arc::new(BoxBlur{radius:2}),FailureSchedule::default()).unwrap();let cropped=full.crop(region.x,region.y,region.width,region.height).unwrap();assert_eq!(part.pixels(),cropped.pixels());}}

#[test]fn oriented_decode_rejects_wrong_format_before_rotation(){let image=pattern(3,2);let ppm=colorpipe::codec::encode_portable(&image,PortableFormat::Ppm,Precision::U8).unwrap();let engine=ColorEngine::new(RenderConfig{orientation:Orientation::Rotate270,..Default::default()}).unwrap();assert!(engine.decode_oriented(&ppm,Some(PortableFormat::Pam)).is_err());assert!(engine.decode_oriented(&ppm,Some(PortableFormat::Ppm)).is_ok());}

#[test]fn transparent_pixels_keep_hidden_color_through_rotation(){let mut pixels=Vec::new();for i in 0..8{pixels.push(if i==0{Rgba::new(1.0,0.0,0.5,0.0)}else{Rgba::new(0.2,0.3,0.4,1.0)});}let image=Image::from_pixels(4,2,pixels).unwrap();let oriented=image.oriented(Orientation::Rotate180).unwrap();assert_eq!(oriented.pixels()[oriented.len()-1],Rgba::new(1.0,0.0,0.5,0.0));}
