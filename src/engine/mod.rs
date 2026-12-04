use std::sync::Arc;
use crate::codec::{decode_portable,encode_portable,PortableFormat};
use crate::color::{ColorTransform,TransferFn};
use crate::composite::{composite_layers,Layer};
use crate::config::{crc32,RenderConfig};
use crate::error::{ColorPipeError,Result};
use crate::pixel::{AlphaMode,Image,Rgba};
use crate::tile::{render_region,render_tiled,FailureSchedule,PixelKernel,Rect,TilePlan};

#[derive(Debug,Clone,PartialEq,Eq)]pub struct RenderReceipt{pub width:usize,pub height:usize,pub tile_count:usize,pub committed_tiles:Vec<usize>,pub pixel_crc32:u32,pub config_crc32:u32}

#[derive(Debug,Clone)]pub struct ColorEngine{config:RenderConfig,source_to_working:ColorTransform,working_to_output:ColorTransform}
impl ColorEngine{
    pub fn new(config:RenderConfig)->Result<Self>{config.validate()?;let linear_working=crate::color::ColorProfile{transfer:TransferFn::Linear,..config.working};let source_to_working=ColorTransform::new(config.source,linear_working)?;let working_to_output=ColorTransform::new(linear_working,config.output)?;Ok(Self{config,source_to_working,working_to_output})}
    pub fn config(&self)->&RenderConfig{&self.config}
    pub fn convert_source_to_working(&self,image:&Image)->Result<Image>{self.check_size(image)?;let mut out=Image::new(image.width(),image.height(),Rgba::TRANSPARENT)?;for(i,p)in image.pixels().iter().copied().enumerate(){let straight=if self.config.alpha_mode==AlphaMode::Premultiplied{p.unpremultiply()}else{p};let rgb=self.source_to_working.convert_encoded(straight.rgb64(),self.config.gamut_map);let q=straight.with_rgb64(rgb);out.pixels_mut()[i]=if self.config.alpha_mode==AlphaMode::Premultiplied{q.premultiply()}else{q};}Ok(out)}
    pub fn convert_working_to_output(&self,image:&Image)->Result<Image>{self.check_size(image)?;let mut out=image.clone();for p in out.pixels_mut(){let straight=if self.config.alpha_mode==AlphaMode::Premultiplied{p.unpremultiply()}else{*p};let q=straight.with_rgb64(self.working_to_output.convert_encoded(straight.rgb64(),self.config.gamut_map));*p=if self.config.alpha_mode==AlphaMode::Premultiplied{q.premultiply()}else{q};}Ok(out)}
    pub fn composite(&self,width:usize,height:usize,layers:&[Layer])->Result<Image>{let pixels=width.checked_mul(height).ok_or_else(||ColorPipeError::InvalidImage("dimensions overflow".into()))?;if pixels>self.config.max_pixels{return Err(ColorPipeError::ResourceLimit{resource:"composite pixels",limit:self.config.max_pixels,requested:pixels});}composite_layers(width,height,layers,self.config.working,self.config.gamut_map)}
    pub fn render_kernel(&self,image:&Image,kernel:Arc<dyn PixelKernel>,failures:FailureSchedule)->Result<(Image,RenderReceipt)>{self.check_size(image)?;let plan=TilePlan::new(image.width(),image.height(),self.config.tile_width,self.config.tile_height,self.config.halo)?;let(out,committed)=render_tiled(image,&plan,self.config.border,kernel,self.config.workers,failures)?;let receipt=self.receipt(&out,plan.tiles.len(),committed)?;Ok((out,receipt))}
    /// Renders only the `region` window of a display-oriented frame, using the
    /// same kernel and border rule as [`Self::render_kernel`].  The result equals
    /// the corresponding crop of a full-frame render.
    pub fn render_kernel_region(&self,image:&Image,region:Rect,kernel:Arc<dyn PixelKernel>,failures:FailureSchedule)->Result<(Image,RenderReceipt)>{
        self.check_size(image)?;
        let(out,committed)=render_region(image,region,self.config.tile_width,self.config.tile_height,self.config.halo,self.config.border,kernel,self.config.workers,failures)?;
        let receipt=self.receipt(&out,committed.len(),committed)?;
        Ok((out,receipt))
    }
    pub fn encode(&self,image:&Image,format:PortableFormat)->Result<Vec<u8>>{self.check_size(image)?;encode_portable(image,format,self.config.precision)}
    /// Decodes a portable raster and applies the configured [`Orientation`].
    ///
    /// The decoded stored raster is rotated/reflected before anything is
    /// returned, so the caller only ever sees the display frame: its width and
    /// height already reflect quarter turns, and any later tile plan or region
    /// uses oriented coordinates.  A size-limit failure is checked against the
    /// *display* dimensions, and orientation is applied in one copy so a failed
    /// decode never yields a half-rotated picture.
    pub fn decode_oriented(&self,bytes:&[u8],format_expected:Option<PortableFormat>)->Result<(Image,PortableFormat)>{
        let(stored,format,_precision)=decode_portable(bytes,self.config.max_pixels)?;
        if let Some(expected)=format_expected{if expected!=format{return Err(ColorPipeError::Decode(format!("expected {expected:?} raster but found {format:?}")));}}
        let oriented=stored.oriented(self.config.orientation)?;
        self.check_size(&oriented)?;
        Ok((oriented,format))
    }
    pub fn decode(&self,bytes:&[u8])->Result<(Image,PortableFormat)>{self.decode_oriented(bytes,None)}
    fn check_size(&self,image:&Image)->Result<()>{if image.len()>self.config.max_pixels{return Err(ColorPipeError::ResourceLimit{resource:"image pixels",limit:self.config.max_pixels,requested:image.len()});}Ok(())}
    fn receipt(&self,image:&Image,tile_count:usize,committed_tiles:Vec<usize>)->Result<RenderReceipt>{let mut bytes=Vec::with_capacity(image.len()*16);for p in image.pixels(){for v in[p.r,p.g,p.b,p.a]{bytes.extend_from_slice(&v.to_bits().to_le_bytes());}}let cfg=self.config.encode_v3()?;Ok(RenderReceipt{width:image.width(),height:image.height(),tile_count,committed_tiles,pixel_crc32:crc32(&bytes),config_crc32:crc32(&cfg)})}
}

impl std::fmt::Display for PortableFormat{
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{match self{Self::Ppm=>write!(f,"Ppm"),Self::Pam=>write!(f,"Pam")}}
}
#[cfg(test)]mod tests{
    use super::*;
    use crate::orient::Orientation;
    use crate::tile::{BoxBlur,IdentityKernel};

    #[test]fn receipt_is_stable_across_workers(){let image=Image::new(9,7,Rgba::new(0.2,0.4,0.6,1.0)).unwrap();let mut a=RenderConfig{tile_width:4,tile_height:3,..Default::default()};let e1=ColorEngine::new(a.clone()).unwrap();let(_,r1)=e1.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();a.workers=4;let e2=ColorEngine::new(a).unwrap();let(_,r2)=e2.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();assert_eq!(r1.pixel_crc32,r2.pixel_crc32);assert_eq!(r1.committed_tiles,r2.committed_tiles);}

    #[test]fn region_render_equals_full_render_crop(){
        // Rotate a stored raster, then ask for a region: it must match rotating
        // the whole picture and cropping the same window.
        let(w,h)=(11,7);let mut pixels=Vec::new();for y in 0..h{for x in 0..w{pixels.push(Rgba::new((x as f32)/(w-1)as f32,(y as f32)/(h-1)as f32,0.3,((x+y)%4)as f32/3.0));}}
        let stored=Image::from_pixels(w,h,pixels).unwrap();
        let rotated=stored.oriented(Orientation::Rotate90).unwrap();
        let cfg=RenderConfig{tile_width:4,tile_height:3,halo:2,border:crate::tile::BorderMode::Mirror,workers:2,..Default::default()};
        let engine=ColorEngine::new(cfg).unwrap();
        let(full,_)=engine.render_kernel(&rotated,Arc::new(BoxBlur{radius:2}),FailureSchedule::default()).unwrap();
        let region=Rect{x:2,y:1,width:5,height:4};
        let(part,_)=engine.render_kernel_region(&rotated,region,Arc::new(BoxBlur{radius:2}),FailureSchedule::default()).unwrap();
        let cropped=full.crop(region.x,region.y,region.width,region.height).unwrap();
        assert_eq!(part.pixels(),cropped.pixels());
    }

    #[test]fn region_failure_publishes_nothing(){let image=Image::new(6,6,Rgba::WHITE).unwrap();let engine=ColorEngine::new(RenderConfig{tile_width:2,tile_height:2,workers:3,..Default::default()}).unwrap();let region=Rect{x:1,y:1,width:4,height:4};let e=engine.render_kernel_region(&image,region,Arc::new(IdentityKernel),FailureSchedule{fail_before_tiles:vec![1]});assert!(e.is_err());}

    #[test]fn full_frame_region_equals_full_frame_render(){
        let image=Image::new(7,5,Rgba::new(0.3,0.6,0.1,1.0)).unwrap();
        let engine=ColorEngine::new(RenderConfig{tile_width:3,tile_height:2,halo:1,workers:2,..Default::default()}).unwrap();
        let full=Rect{x:0,y:0,width:image.width(),height:image.height()};
        let(a,_)=engine.render_kernel(&image,Arc::new(BoxBlur{radius:1}),FailureSchedule::default()).unwrap();
        let(b,_)=engine.render_kernel_region(&image,full,Arc::new(BoxBlur{radius:1}),FailureSchedule::default()).unwrap();
        assert_eq!(a.pixels(),b.pixels());
    }

    #[test]fn oriented_decode_swaps_dimensions_and_local_coords(){let stored=Image::from_pixels(2,3,vec![Rgba::new(0.1,0.2,0.3,0.0),Rgba::WHITE,Rgba::BLACK,Rgba::WHITE,Rgba::new(0.4,0.5,0.6,0.0),Rgba::WHITE]).unwrap();let bytes=encode_portable(&stored,PortableFormat::Pam,crate::config::Precision::U16).unwrap();let engine=ColorEngine::new(RenderConfig{orientation:Orientation::Rotate90,..Default::default()}).unwrap();let(image,format)=engine.decode(&bytes).unwrap();assert_eq!(format,PortableFormat::Pam);assert_eq!((image.width(),image.height()), (3,2));assert_eq!(image.get(0,0).unwrap().a,0.0);}
}
