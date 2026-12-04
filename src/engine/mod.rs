use std::sync::Arc;
use crate::codec::{decode_portable,encode_portable_dithered,encode_portable_tiled,PortableFormat};
use crate::color::{ColorTransform,TransferFn};
use crate::composite::{composite_layers,Layer};
use crate::config::{crc32,RenderConfig};
use crate::dither::DitherMode;
use crate::error::{ColorPipeError,Result};
use crate::pixel::{AlphaMode,Image,Rgba};
use crate::tile::{render_tiled,FailureSchedule,PixelKernel,TilePlan};

#[derive(Debug,Clone,PartialEq,Eq)]pub struct RenderReceipt{pub width:usize,pub height:usize,pub tile_count:usize,pub committed_tiles:Vec<usize>,pub pixel_crc32:u32,pub config_crc32:u32}

#[derive(Debug,Clone)]pub struct ColorEngine{config:RenderConfig,source_to_working:ColorTransform,working_to_output:ColorTransform}
impl ColorEngine{
    pub fn new(config:RenderConfig)->Result<Self>{config.validate()?;let linear_working=crate::color::ColorProfile{transfer:TransferFn::Linear,..config.working};let source_to_working=ColorTransform::new(config.source,linear_working)?;let working_to_output=ColorTransform::new(linear_working,config.output)?;Ok(Self{config,source_to_working,working_to_output})}
    pub fn config(&self)->&RenderConfig{&self.config}
    pub fn convert_source_to_working(&self,image:&Image)->Result<Image>{self.check_size(image)?;let mut out=Image::new(image.width(),image.height(),Rgba::TRANSPARENT)?;for(i,p)in image.pixels().iter().copied().enumerate(){let straight=if self.config.alpha_mode==AlphaMode::Premultiplied{p.unpremultiply()}else{p};let rgb=self.source_to_working.convert_encoded(straight.rgb64(),self.config.gamut_map);let q=straight.with_rgb64(rgb);out.pixels_mut()[i]=if self.config.alpha_mode==AlphaMode::Premultiplied{q.premultiply()}else{q};}Ok(out)}
    pub fn convert_working_to_output(&self,image:&Image)->Result<Image>{self.check_size(image)?;let mut out=image.clone();for p in out.pixels_mut(){let straight=if self.config.alpha_mode==AlphaMode::Premultiplied{p.unpremultiply()}else{*p};let q=straight.with_rgb64(self.working_to_output.convert_encoded(straight.rgb64(),self.config.gamut_map));*p=if self.config.alpha_mode==AlphaMode::Premultiplied{q.premultiply()}else{q};}Ok(out)}
    pub fn composite(&self,width:usize,height:usize,layers:&[Layer])->Result<Image>{let pixels=width.checked_mul(height).ok_or_else(||ColorPipeError::InvalidImage("dimensions overflow".into()))?;if pixels>self.config.max_pixels{return Err(ColorPipeError::ResourceLimit{resource:"composite pixels",limit:self.config.max_pixels,requested:pixels});}composite_layers(width,height,layers,self.config.working,self.config.gamut_map)}
    pub fn render_kernel(&self,image:&Image,kernel:Arc<dyn PixelKernel>,failures:FailureSchedule)->Result<(Image,RenderReceipt)>{self.check_size(image)?;let plan=TilePlan::new(image.width(),image.height(),self.config.tile_width,self.config.tile_height,self.config.halo)?;let(out,committed)=render_tiled(image,&plan,self.config.border,kernel,self.config.workers,failures)?;let receipt=self.receipt(&out,plan.tiles.len(),committed)?;Ok((out,receipt))}
    /// Encode using the configured dither mode.  Because the default configuration
    /// has [`DitherMode::Off`], this is byte-identical to the historical encoding
    /// unless dithering was explicitly enabled.
    pub fn encode_dithered(&self,image:&Image,format:PortableFormat)->Result<Vec<u8>>{self.check_size(image)?;encode_portable_dithered(image,format,self.config.precision,self.config.dither)}
    /// Encode with an explicit dither mode, overriding the configuration.
    pub fn encode_with(&self,image:&Image,format:PortableFormat,dither:DitherMode)->Result<Vec<u8>>{self.check_size(image)?;encode_portable_dithered(image,format,self.config.precision,dither)}
    /// Tile-partitioned, dither-aware encoding.  Bytes are independent of the
    /// worker count and equal to [`Self::encode_dithered`].  A failure discards
    /// the partial result, so retrying never re-applies diffusion.
    pub fn encode_tiled(&self,image:&Image,format:PortableFormat,failures:FailureSchedule)->Result<Vec<u8>>{self.check_size(image)?;encode_portable_tiled(image,format,self.config.precision,self.config.dither,self.config.tile_width,self.config.tile_height,self.config.workers,failures)}
    /// Encode with the configured dither mode, returning the portable bytes and
    /// the encoded configuration bytes together.
    pub fn encode_with_config(&self,image:&Image,format:PortableFormat)->Result<(Vec<u8>,Vec<u8>)>{Ok((self.encode_dithered(image,format)?,self.config.encode_v2()?))}
    /// Encode honoring the configured dither mode.  With the default
    /// [`DitherMode::Off`] this is byte-for-byte the historical encoding.
    pub fn encode(&self,image:&Image,format:PortableFormat)->Result<Vec<u8>>{self.check_size(image)?;encode_portable_dithered(image,format,self.config.precision,self.config.dither)}
    pub fn decode(&self,bytes:&[u8])->Result<(Image,PortableFormat)>{let(image,format,_precision)=decode_portable(bytes,self.config.max_pixels)?;Ok((image,format))}
    fn check_size(&self,image:&Image)->Result<()>{if image.len()>self.config.max_pixels{return Err(ColorPipeError::ResourceLimit{resource:"image pixels",limit:self.config.max_pixels,requested:image.len()});}Ok(())}
    fn receipt(&self,image:&Image,tile_count:usize,committed_tiles:Vec<usize>)->Result<RenderReceipt>{let mut bytes=Vec::with_capacity(image.len()*16);for p in image.pixels(){for v in[p.r,p.g,p.b,p.a]{bytes.extend_from_slice(&v.to_bits().to_le_bytes());}}let cfg=self.config.encode_v2()?;Ok(RenderReceipt{width:image.width(),height:image.height(),tile_count,committed_tiles,pixel_crc32:crc32(&bytes),config_crc32:crc32(&cfg)})}
}

#[cfg(test)]mod tests{use super::*;use crate::tile::IdentityKernel;#[test]fn receipt_is_stable_across_workers(){let image=Image::new(9,7,Rgba::new(0.2,0.4,0.6,1.0)).unwrap();let mut a=RenderConfig{tile_width:4,tile_height:3,..Default::default()};let e1=ColorEngine::new(a.clone()).unwrap();let(_,r1)=e1.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();a.workers=4;let e2=ColorEngine::new(a).unwrap();let(_,r2)=e2.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();assert_eq!(r1.pixel_crc32,r2.pixel_crc32);assert_eq!(r1.committed_tiles,r2.committed_tiles);}}
