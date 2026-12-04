//! Incremental frame updates on top of a committed baseline.
//!
//! An [`IncrementalRenderer`] keeps the last successfully rendered input and
//! output.  When only a small rectangle of the input changes, `update`
//! re-renders just the tiles whose cores intersect the dirty rectangle dilated
//! by the kernel radius and commits them on top of the previous frame.
//!
//! Contracts:
//!
//! - The dirty output region is the dirty input rectangle dilated by the
//!   kernel radius.  Border sampling never propagates influence farther than
//!   the kernel radius: clamp and mirror only remap out-of-range coordinates
//!   back into that neighbourhood, so every output that could observe the
//!   change is re-rendered, including outputs that reach the changed input
//!   only through edge mirroring.  Every other output pixel keeps its
//!   previous bytes exactly.
//! - Partial reuse is rejected with [`ColorPipeError::ReuseRejected`] when
//!   the render configuration, the input dimensions, or the kernel radius
//!   changed since the baseline, or when the new input differs anywhere
//!   outside the declared dirty rectangle.
//! - A failed update commits nothing: the previous frame stays readable and
//!   a later successful retry is bit-identical to a full recompute of the
//!   new input.

use std::sync::Arc;
use crate::engine::{ColorEngine,RenderReceipt};
use crate::error::{ColorPipeError,Result};
use crate::pixel::{Image,Rgba};
use crate::tile::{render_tiles,FailureSchedule,PixelKernel,Rect,TilePlan};

#[derive(Debug,Clone)]
pub struct IncrementalRenderer{
    input:Image,
    output:Image,
    receipt:RenderReceipt,
    config_fingerprint:Vec<u8>,
    plan:TilePlan,
    kernel_radius:usize,
}

impl IncrementalRenderer{
    /// Renders `image` in full and commits it as the baseline frame.  The
    /// same kernel must be supplied to every later `update`.
    pub fn new(engine:&ColorEngine,image:&Image,kernel:Arc<dyn PixelKernel>,failures:FailureSchedule)->Result<Self>{
        let kernel_radius=kernel.radius();
        let(output,receipt)=engine.render_kernel(image,kernel,failures)?;
        let plan=TilePlan::new(image.width(),image.height(),engine.config().tile_width,engine.config().tile_height,engine.config().halo)?;
        let config_fingerprint=engine.config().encode_v2()?;
        Ok(Self{input:image.clone(),output,receipt,config_fingerprint,plan,kernel_radius})
    }
    /// The last successfully committed frame.
    pub fn output(&self)->&Image{&self.output}
    /// The input that produced the committed frame.
    pub fn input(&self)->&Image{&self.input}
    /// The receipt of the committed frame.
    pub fn receipt(&self)->&RenderReceipt{&self.receipt}
    /// Re-renders only the outputs affected by `dirty` and commits them on
    /// top of the previous frame.  `new_input` must have the baseline
    /// dimensions and match the committed input bit-for-bit outside `dirty`.
    /// On any error the committed frame is left untouched.
    pub fn update(&mut self,engine:&ColorEngine,new_input:&Image,dirty:Rect,kernel:Arc<dyn PixelKernel>,failures:FailureSchedule)->Result<RenderReceipt>{
        if engine.config().encode_v2()?!=self.config_fingerprint{return Err(ColorPipeError::ReuseRejected("render configuration changed since baseline".into()));}
        if new_input.width()!=self.input.width()||new_input.height()!=self.input.height(){return Err(ColorPipeError::ReuseRejected("input dimensions changed since baseline".into()));}
        if kernel.radius()!=self.kernel_radius{return Err(ColorPipeError::ReuseRejected("kernel radius changed since baseline".into()));}
        if dirty.width==0||dirty.height==0{return Err(ColorPipeError::InvalidImage("dirty rectangle must be non-empty".into()));}
        if dirty.right()>self.input.width()||dirty.bottom()>self.input.height(){return Err(ColorPipeError::InvalidImage(format!("dirty rectangle {dirty:?} exceeds {}x{}",self.input.width(),self.input.height())));}
        verify_unchanged_outside(&self.input,new_input,dirty)?;
        let affected=dirty.dilated(self.kernel_radius,self.input.width(),self.input.height());
        let tiles:Vec<_>=self.plan.tiles.iter().cloned().filter(|t|t.core.intersects(affected)).collect();
        let results=render_tiles(new_input,&self.plan,&tiles,engine.config().border,kernel,engine.config().workers,failures)?;
        let mut candidate=self.output.clone();
        for result in &results{for ly in 0..result.core.height{for lx in 0..result.core.width{candidate.set(result.core.x+lx,result.core.y+ly,result.pixels[ly*result.core.width+lx])?;}}}
        let committed=results.iter().map(|r|r.id).collect();
        let receipt=engine.receipt(&candidate,self.plan.tiles.len(),committed)?;
        self.input=new_input.clone();
        self.output=candidate;
        self.receipt=receipt.clone();
        Ok(receipt)
    }
}

fn verify_unchanged_outside(old:&Image,new:&Image,dirty:Rect)->Result<()>{
    let width=old.width();
    for y in 0..old.height(){
        let inside=y>=dirty.y&&y<dirty.bottom();
        let(left,right)=if inside{(dirty.x,dirty.right())}else{(0,0)};
        for x in 0..left{verify_pixel(old,new,x,y)?;}
        for x in right..width{verify_pixel(old,new,x,y)?;}
    }
    Ok(())
}

fn verify_pixel(old:&Image,new:&Image,x:usize,y:usize)->Result<()>{
    let a=old.get(x,y)?;
    let b=new.get(x,y)?;
    if !bit_eq(a,b){return Err(ColorPipeError::ReuseRejected(format!("input changed outside the dirty rectangle at ({x},{y})")));}
    Ok(())
}

fn bit_eq(a:Rgba,b:Rgba)->bool{a.r.to_bits()==b.r.to_bits()&&a.g.to_bits()==b.g.to_bits()&&a.b.to_bits()==b.b.to_bits()&&a.a.to_bits()==b.a.to_bits()}
