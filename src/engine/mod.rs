use std::path::Path;
use std::sync::Arc;
use crate::codec::{decode_portable,encode_portable,PortableFormat};
use crate::color::{ColorTransform,TransferFn};
use crate::composite::{composite_layers,Layer};
use crate::config::{crc32,RenderConfig};
use crate::error::{ColorPipeError,Result};
use crate::pixel::{AlphaMode,Image,Rgba};
use crate::receipt::{JobBinding, ResumeReport, ReceiptBackend};
use crate::tile::{render_tiled,FailureSchedule,PixelKernel,TilePlan};

#[derive(Debug,Clone,PartialEq,Eq)]pub struct RenderReceipt{pub width:usize,pub height:usize,pub tile_count:usize,pub committed_tiles:Vec<usize>,pub pixel_crc32:u32,pub config_crc32:u32}

/// Result of a recoverable engine render: the assembled image, the same
/// [`RenderReceipt`] a one-shot `render_kernel` call would produce, and the
/// per-tile reuse/rebuild accounting.
#[derive(Debug)]
pub struct RecoveredRender {
    pub image: Image,
    pub receipt: RenderReceipt,
    pub report: ResumeReport,
    pub binding: JobBinding,
}

#[derive(Debug,Clone)]pub struct ColorEngine{config:RenderConfig,source_to_working:ColorTransform,working_to_output:ColorTransform}
impl ColorEngine{
    pub fn new(config:RenderConfig)->Result<Self>{config.validate()?;let linear_working=crate::color::ColorProfile{transfer:TransferFn::Linear,..config.working};let source_to_working=ColorTransform::new(config.source,linear_working)?;let working_to_output=ColorTransform::new(linear_working,config.output)?;Ok(Self{config,source_to_working,working_to_output})}
    pub fn config(&self)->&RenderConfig{&self.config}
    pub fn convert_source_to_working(&self,image:&Image)->Result<Image>{self.check_size(image)?;let mut out=Image::new(image.width(),image.height(),Rgba::TRANSPARENT)?;for(i,p)in image.pixels().iter().copied().enumerate(){let straight=if self.config.alpha_mode==AlphaMode::Premultiplied{p.unpremultiply()}else{p};let rgb=self.source_to_working.convert_encoded(straight.rgb64(),self.config.gamut_map);let q=straight.with_rgb64(rgb);out.pixels_mut()[i]=if self.config.alpha_mode==AlphaMode::Premultiplied{q.premultiply()}else{q};}Ok(out)}
    pub fn convert_working_to_output(&self,image:&Image)->Result<Image>{self.check_size(image)?;let mut out=image.clone();for p in out.pixels_mut(){let straight=if self.config.alpha_mode==AlphaMode::Premultiplied{p.unpremultiply()}else{*p};let q=straight.with_rgb64(self.working_to_output.convert_encoded(straight.rgb64(),self.config.gamut_map));*p=if self.config.alpha_mode==AlphaMode::Premultiplied{q.premultiply()}else{q};}Ok(out)}
    pub fn composite(&self,width:usize,height:usize,layers:&[Layer])->Result<Image>{let pixels=width.checked_mul(height).ok_or_else(||ColorPipeError::InvalidImage("dimensions overflow".into()))?;if pixels>self.config.max_pixels{return Err(ColorPipeError::ResourceLimit{resource:"composite pixels",limit:self.config.max_pixels,requested:pixels});}composite_layers(width,height,layers,self.config.working,self.config.gamut_map)}
    pub fn render_kernel(&self,image:&Image,kernel:Arc<dyn PixelKernel>,failures:FailureSchedule)->Result<(Image,RenderReceipt)>{self.check_size(image)?;let plan=TilePlan::new(image.width(),image.height(),self.config.tile_width,self.config.tile_height,self.config.halo)?;let(out,committed)=render_tiled(image,&plan,self.config.border,kernel,self.config.workers,failures)?;let receipt=self.receipt(&out,plan.tiles.len(),committed)?;Ok((out,receipt))}
    /// Render with recoverable per-tile receipts backed by `store`.
    ///
    /// The receipt binding covers this engine's full configuration (via its
    /// canonical v2 encoding), the input pixels, the derived tile plan and the
    /// kernel identity.  Verified cores already present are reused; missing
    /// or unverifiable tiles are rendered and persisted atomically as they
    /// complete.  The returned [`RecoveredRender::receipt`] is identical to
    /// the one produced by [`ColorEngine::render_kernel`] for a complete
    /// render of the same input.
    pub fn render_kernel_recoverable<S: ReceiptBackend>(&self,image:&Image,kernel:Arc<dyn PixelKernel>,failures:FailureSchedule,store:&S)->Result<RecoveredRender>{
        self.check_size(image)?;
        let plan=TilePlan::new(image.width(),image.height(),self.config.tile_width,self.config.tile_height,self.config.halo)?;
        let binding=JobBinding::new(&self.config,image,&plan,kernel.as_ref())?;
        let resumed=crate::receipt::render_tiled_with_receipts(image,&plan,self.config.border,kernel,self.config.workers,failures,&binding,store)?;
        let receipt=self.receipt(&resumed.image,plan.tiles.len(),resumed.committed.clone())?;
        Ok(RecoveredRender{image:resumed.image,receipt,report:resumed.report,binding:resumed.binding})
    }
    /// Alias for [`ColorEngine::render_kernel_recoverable`] emphasizing
    /// cross-process resume.
    pub fn render_kernel_resumable<S: ReceiptBackend>(&self,image:&Image,kernel:Arc<dyn PixelKernel>,failures:FailureSchedule,store:&S)->Result<RecoveredRender>{
        self.render_kernel_recoverable(image,kernel,failures,store)
    }
    /// Convenience entry point using a filesystem [`crate::receipt::ReceiptStore`]
    /// rooted at `dir`.  The directory is created if absent.
    pub fn render_kernel_with_receipt_dir(&self,image:&Image,kernel:Arc<dyn PixelKernel>,failures:FailureSchedule,dir:impl AsRef<Path>)->Result<RecoveredRender>{
        let store=crate::receipt::ReceiptStore::new(dir)?;
        self.render_kernel_recoverable(image,kernel,failures,&store)
    }
    pub fn encode(&self,image:&Image,format:PortableFormat)->Result<Vec<u8>>{self.check_size(image)?;encode_portable(image,format,self.config.precision)}
    pub fn decode(&self,bytes:&[u8])->Result<(Image,PortableFormat)>{let(image,format,_precision)=decode_portable(bytes,self.config.max_pixels)?;Ok((image,format))}
    fn check_size(&self,image:&Image)->Result<()>{if image.len()>self.config.max_pixels{return Err(ColorPipeError::ResourceLimit{resource:"image pixels",limit:self.config.max_pixels,requested:image.len()});}Ok(())}
    fn receipt(&self,image:&Image,tile_count:usize,committed_tiles:Vec<usize>)->Result<RenderReceipt>{let mut bytes=Vec::with_capacity(image.len()*16);for p in image.pixels(){for v in[p.r,p.g,p.b,p.a]{bytes.extend_from_slice(&v.to_bits().to_le_bytes());}}let cfg=self.config.encode_v2()?;Ok(RenderReceipt{width:image.width(),height:image.height(),tile_count,committed_tiles,pixel_crc32:crc32(&bytes),config_crc32:crc32(&cfg)})}
}

#[cfg(test)]mod tests{use super::*;use crate::tile::IdentityKernel;#[test]fn receipt_is_stable_across_workers(){let image=Image::new(9,7,Rgba::new(0.2,0.4,0.6,1.0)).unwrap();let mut a=RenderConfig{tile_width:4,tile_height:3,..Default::default()};let e1=ColorEngine::new(a.clone()).unwrap();let(_,r1)=e1.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();a.workers=4;let e2=ColorEngine::new(a).unwrap();let(_,r2)=e2.render_kernel(&image,Arc::new(IdentityKernel),FailureSchedule::default()).unwrap();assert_eq!(r1.pixel_crc32,r2.pixel_crc32);assert_eq!(r1.committed_tiles,r2.committed_tiles);}}
