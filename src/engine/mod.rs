use std::sync::Arc;
use crate::codec::{decode_portable,encode_portable,PortableFormat};
use crate::color::{ColorTransform,GamutMap,TransferFn};
use crate::composite::{composite_layers,Layer};
use crate::config::{crc32,RenderConfig};
use crate::error::{ColorPipeError,Result};
use crate::pixel::{AlphaMode,Image,Rgba};
use crate::tile::{render_tiled,FailureSchedule,PixelKernel,TilePlan};

/// Shared per-pixel conversion used by both the whole-image and the tiled
/// entries.  Alpha-zero pixels canonicalize to transparent black so hidden
/// RGB can never influence the result.
fn convert_pixel(transform:ColorTransform,gamut:GamutMap,alpha_mode:AlphaMode,p:Rgba)->Rgba{
    let straight=if alpha_mode==AlphaMode::Premultiplied{p.unpremultiply()}else{p};
    if straight.a==0.0{return Rgba::TRANSPARENT;}
    let q=straight.with_rgb64(transform.convert_encoded(straight.rgb64(),gamut));
    if alpha_mode==AlphaMode::Premultiplied{q.premultiply()}else{q}
}

#[derive(Debug,Clone,Copy)]
struct OutputConvertKernel{transform:ColorTransform,gamut:GamutMap,alpha_mode:AlphaMode}
impl PixelKernel for OutputConvertKernel{
    fn radius(&self)->usize{0}
    fn apply(&self,sample:&dyn Fn(isize,isize)->Rgba,x:isize,y:isize)->Rgba{convert_pixel(self.transform,self.gamut,self.alpha_mode,sample(x,y))}
}

#[derive(Debug,Clone,PartialEq,Eq)]pub struct RenderReceipt{pub width:usize,pub height:usize,pub tile_count:usize,pub committed_tiles:Vec<usize>,pub pixel_crc32:u32,pub config_crc32:u32}

#[derive(Debug,Clone)]pub struct ColorEngine{config:RenderConfig,source_to_working:ColorTransform,working_to_output:ColorTransform}
impl ColorEngine{
    pub fn new(config:RenderConfig)->Result<Self>{config.validate()?;let linear_working=crate::color::ColorProfile{transfer:TransferFn::Linear,..config.working};let source_to_working=ColorTransform::new(config.source,linear_working)?;let working_to_output=ColorTransform::new(linear_working,config.output)?;Ok(Self{config,source_to_working,working_to_output})}
    pub fn config(&self)->&RenderConfig{&self.config}
    pub fn convert_source_to_working(&self,image:&Image)->Result<Image>{self.check_size(image)?;let mut out=Image::new(image.width(),image.height(),Rgba::TRANSPARENT)?;for(i,p)in image.pixels().iter().copied().enumerate(){out.pixels_mut()[i]=convert_pixel(self.source_to_working,self.config.gamut_map,self.config.alpha_mode,p);}Ok(out)}
    pub fn convert_working_to_output(&self,image:&Image)->Result<Image>{self.check_size(image)?;let mut out=image.clone();for p in out.pixels_mut(){*p=convert_pixel(self.working_to_output,self.config.gamut_map,self.config.alpha_mode,*p);}Ok(out)}
    /// Tile entry for the working→output conversion.  Every output pixel is
    /// evaluated by the same per-pixel function as
    /// [`Self::convert_working_to_output`], so encoding either result yields
    /// identical bytes.
    pub fn convert_working_to_output_tiled(&self,image:&Image)->Result<(Image,RenderReceipt)>{let kernel=Arc::new(OutputConvertKernel{transform:self.working_to_output,gamut:self.config.gamut_map,alpha_mode:self.config.alpha_mode});self.render_kernel(image,kernel,FailureSchedule::default())}
    /// Composite the layers in the linear working profile, then convert the
    /// result into the output profile with the configured gamut mapping.
    pub fn composite_to_output(&self,width:usize,height:usize,layers:&[Layer])->Result<Image>{let composed=self.composite(width,height,layers)?;self.convert_working_to_output(&composed)}
    /// Wired pipeline: linear composite → output conversion → portable encode.
    pub fn composite_to_portable(&self,width:usize,height:usize,layers:&[Layer],format:PortableFormat)->Result<Vec<u8>>{self.encode(&self.composite_to_output(width,height,layers)?,format)}
    pub fn composite(&self,width:usize,height:usize,layers:&[Layer])->Result<Image>{let pixels=width.checked_mul(height).ok_or_else(||ColorPipeError::InvalidImage("dimensions overflow".into()))?;if pixels>self.config.max_pixels{return Err(ColorPipeError::ResourceLimit{resource:"composite pixels",limit:self.config.max_pixels,requested:pixels});}composite_layers(width,height,layers,self.config.working,self.config.gamut_map)}
    pub fn render_kernel(&self,image:&Image,kernel:Arc<dyn PixelKernel>,failures:FailureSchedule)->Result<(Image,RenderReceipt)>{self.check_size(image)?;let plan=TilePlan::new(image.width(),image.height(),self.config.tile_width,self.config.tile_height,self.config.halo)?;let(out,committed)=render_tiled(image,&plan,self.config.border,kernel,self.config.workers,failures)?;let receipt=self.receipt(&out,plan.tiles.len(),committed)?;Ok((out,receipt))}
    pub fn encode(&self,image:&Image,format:PortableFormat)->Result<Vec<u8>>{self.check_size(image)?;encode_portable(image,format,self.config.precision)}
    pub fn decode(&self,bytes:&[u8])->Result<(Image,PortableFormat)>{let(image,format,_precision)=decode_portable(bytes,self.config.max_pixels)?;Ok((image,format))}
    fn check_size(&self,image:&Image)->Result<()>{if image.len()>self.config.max_pixels{return Err(ColorPipeError::ResourceLimit{resource:"image pixels",limit:self.config.max_pixels,requested:image.len()});}Ok(())}
    fn receipt(&self,image:&Image,tile_count:usize,committed_tiles:Vec<usize>)->Result<RenderReceipt>{let mut bytes=Vec::with_capacity(image.len()*16);for p in image.pixels(){for v in[p.r,p.g,p.b,p.a]{bytes.extend_from_slice(&v.to_bits().to_le_bytes());}}let cfg=self.config.encode_v2()?;Ok(RenderReceipt{width:image.width(),height:image.height(),tile_count,committed_tiles,pixel_crc32:crc32(&bytes),config_crc32:crc32(&cfg)})}
}

#[cfg(test)]mod tests{use super::*;use crate::tile::IdentityKernel;#[test]fn receipt_is_stable_across_workers(){let image=Image::new(9,7,Rgba::new(0.2,0.4,0.6,1.0)).unwrap();let mut a=RenderConfig{tile_width:4,tile_height:3,..Default::default()};let e1=ColorEngine::new(a.clone()).unwrap();let(_,r1)=e1.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();a.workers=4;let e2=ColorEngine::new(a).unwrap();let(_,r2)=e2.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();assert_eq!(r1.pixel_crc32,r2.pixel_crc32);assert_eq!(r1.committed_tiles,r2.committed_tiles);}

#[test]fn tiled_and_whole_image_entries_match_bitwise(){let pixels=vec![Rgba::new(1.4,0.35,-0.1,1.0),Rgba::new(0.9,0.1,0.7,0.0),Rgba::new(0.2,0.4,0.6,0.5),Rgba::new(-0.3,1.2,0.5,0.8),Rgba::new(0.0,0.0,0.0,0.0),Rgba::new(1.0,1.0,1.0,1.0)];let image=Image::from_pixels(3,2,pixels).unwrap();let config=RenderConfig{gamut_map:GamutMap::PerceptualCompress,tile_width:2,tile_height:1,workers:3,..Default::default()};let engine=ColorEngine::new(config).unwrap();let whole=engine.convert_working_to_output(&image).unwrap();let(tiled,receipt)=engine.convert_working_to_output_tiled(&image).unwrap();assert_eq!(whole,tiled);assert_eq!(receipt.tile_count,4);assert_eq!(engine.encode(&whole,PortableFormat::Pam).unwrap(),engine.encode(&tiled,PortableFormat::Pam).unwrap());}

#[test]fn transparent_hidden_rgb_is_canonicalized(){let image=Image::from_pixels(2,1,vec![Rgba::new(0.9,0.8,0.7,0.0),Rgba::new(0.5,0.5,0.5,1.0)]).unwrap();let engine=ColorEngine::new(RenderConfig::default()).unwrap();let out=engine.convert_working_to_output(&image).unwrap();assert_eq!(out.get(0,0).unwrap(),Rgba::TRANSPARENT);let working=engine.convert_source_to_working(&image).unwrap();assert_eq!(working.get(0,0).unwrap(),Rgba::TRANSPARENT);}}
