use std::env;
use std::fs;
use std::sync::Arc;
use colorpipe::codec::PortableFormat;
use colorpipe::config::{Precision,RenderConfig};
use colorpipe::pixel::{Image,Rgba};
use colorpipe::tile::{BoxBlur,FailureSchedule};
use colorpipe::ColorEngine;

fn main()->Result<(),Box<dyn std::error::Error>>{
    let path=env::args().nth(1).unwrap_or_else(||"colorpipe-demo.pam".into());
    let mut pixels=Vec::new();let(width,height)=(96,64);
    for y in 0..height{for x in 0..width{let a=0.25+0.75*(x as f32/(width-1)as f32);pixels.push(Rgba::new(x as f32/(width-1)as f32,y as f32/(height-1)as f32,0.35,a));}}
    let image=Image::from_pixels(width,height,pixels)?;
    let config=RenderConfig{precision:Precision::U16,tile_width:24,tile_height:20,halo:2,workers:4,..Default::default()};
    let engine=ColorEngine::new(config)?;let working=engine.convert_source_to_working(&image)?;let(rendered,receipt)=engine.render_kernel(&working,Arc::new(BoxBlur{radius:2}),FailureSchedule::default())?;let output=engine.convert_working_to_output(&rendered)?;let bytes=engine.encode(&output,PortableFormat::Pam)?;fs::write(&path,bytes)?;
    println!("wrote {path}: {}x{}, {} tiles, pixel crc32 {:08x}",receipt.width,receipt.height,receipt.tile_count,receipt.pixel_crc32);Ok(())
}
