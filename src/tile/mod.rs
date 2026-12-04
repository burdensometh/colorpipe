use std::collections::BTreeMap;
use std::sync::{Arc,Mutex};
use std::thread;
use crate::error::{ColorPipeError,Result};
use crate::pixel::{Image,Rgba};

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum BorderMode{Clamp,Mirror,Transparent}
impl BorderMode{pub fn tag(self)->u8{match self{Self::Clamp=>0,Self::Mirror=>1,Self::Transparent=>2}}pub fn from_tag(v:u8)->Result<Self>{match v{0=>Ok(Self::Clamp),1=>Ok(Self::Mirror),2=>Ok(Self::Transparent),_=>Err(ColorPipeError::Decode(format!("invalid border mode {v}")))}}}

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct Rect{pub x:usize,pub y:usize,pub width:usize,pub height:usize}
impl Rect{pub fn right(self)->usize{self.x+self.width}pub fn bottom(self)->usize{self.y+self.height}pub fn contains(self,x:usize,y:usize)->bool{x>=self.x&&x<self.right()&&y>=self.y&&y<self.bottom()}}

#[derive(Debug,Clone,PartialEq,Eq)]
pub struct TileSpec{pub id:usize,pub core:Rect,pub sample:Rect,pub core_offset_x:usize,pub core_offset_y:usize}

#[derive(Debug,Clone,PartialEq,Eq)]
pub struct TilePlan{pub image_width:usize,pub image_height:usize,pub tile_width:usize,pub tile_height:usize,pub halo:usize,pub tiles:Vec<TileSpec>}
impl TilePlan{
    pub fn new(image_width:usize,image_height:usize,tile_width:usize,tile_height:usize,halo:usize)->Result<Self>{
        if image_width==0||image_height==0||tile_width==0||tile_height==0{return Err(ColorPipeError::InvalidConfig("image and tile dimensions must be non-zero".into()));}
        let cols=image_width.div_ceil(tile_width);let rows=image_height.div_ceil(tile_height);let count=cols.checked_mul(rows).ok_or_else(||ColorPipeError::InvalidConfig("tile count overflow".into()))?;
        let mut tiles=Vec::with_capacity(count);
        for row in 0..rows{for col in 0..cols{let x=col*tile_width;let y=row*tile_height;let width=tile_width.min(image_width-x);let height=tile_height.min(image_height-y);let sx=x.saturating_sub(halo);let sy=y.saturating_sub(halo);let sr=(x+width).saturating_add(halo).min(image_width);let sb=(y+height).saturating_add(halo).min(image_height);tiles.push(TileSpec{id:row*cols+col,core:Rect{x,y,width,height},sample:Rect{x:sx,y:sy,width:sr-sx,height:sb-sy},core_offset_x:x-sx,core_offset_y:y-sy});}}
        Ok(Self{image_width,image_height,tile_width,tile_height,halo,tiles})
    }
    pub fn validate_cover(&self)->Result<()> {let mut visits=vec![0u8;self.image_width*self.image_height];for t in &self.tiles{for y in t.core.y..t.core.bottom(){for x in t.core.x..t.core.right(){visits[y*self.image_width+x]=visits[y*self.image_width+x].saturating_add(1);}}}if visits.iter().any(|v|*v!=1){return Err(ColorPipeError::Render("tile cores do not cover every pixel exactly once".into()));}Ok(())}
}

pub trait PixelKernel:Send+Sync{fn radius(&self)->usize;fn apply(&self,sample:&dyn Fn(isize,isize)->Rgba,x:isize,y:isize)->Rgba;}

#[derive(Debug,Clone,Copy)]pub struct IdentityKernel;
impl PixelKernel for IdentityKernel{fn radius(&self)->usize{0}fn apply(&self,sample:&dyn Fn(isize,isize)->Rgba,x:isize,y:isize)->Rgba{sample(x,y)}}

#[derive(Debug,Clone,Copy)]pub struct BoxBlur{pub radius:usize}
impl PixelKernel for BoxBlur{fn radius(&self)->usize{self.radius}fn apply(&self,sample:&dyn Fn(isize,isize)->Rgba,x:isize,y:isize)->Rgba{let r=self.radius as isize;let mut sum=[0.0f64;4];let mut n=0.0;for dy in -r..=r{for dx in -r..=r{let p=sample(x+dx,y+dy);sum[0]+=p.r as f64;sum[1]+=p.g as f64;sum[2]+=p.b as f64;sum[3]+=p.a as f64;n+=1.0;}}Rgba::new((sum[0]/n)as f32,(sum[1]/n)as f32,(sum[2]/n)as f32,(sum[3]/n)as f32)}}

#[derive(Debug,Clone,Default)]
pub struct FailureSchedule{pub fail_before_tiles:Vec<usize>}
impl FailureSchedule{pub fn should_fail(&self,id:usize)->bool{self.fail_before_tiles.binary_search(&id).is_ok()}pub fn normalized(mut self)->Self{self.fail_before_tiles.sort_unstable();self.fail_before_tiles.dedup();self}}

#[derive(Debug,Clone)]pub struct TileResult{pub id:usize,pub core:Rect,pub pixels:Vec<Rgba>}

pub fn render_tiled(image:&Image,plan:&TilePlan,border:BorderMode,kernel:Arc<dyn PixelKernel>,workers:usize,failures:FailureSchedule)->Result<(Image,Vec<usize>)>{
    if image.width()!=plan.image_width||image.height()!=plan.image_height{return Err(ColorPipeError::Render("plan dimensions do not match image".into()));}
    if workers==0{return Err(ColorPipeError::InvalidConfig("worker count must be non-zero".into()));}
    if plan.halo<kernel.radius(){return Err(ColorPipeError::Render(format!("halo {} is smaller than kernel radius {}",plan.halo,kernel.radius())));}
    plan.validate_cover()?;
    let mut map=run_tiles(image,&plan.tiles,border,kernel,workers,failures)?;
    let mut output=Image::new(image.width(),image.height(),Rgba::TRANSPARENT)?;let mut committed=Vec::new();
    for tile in &plan.tiles{let result=map.remove(&tile.id).ok_or_else(||ColorPipeError::Render(format!("missing tile result {}",tile.id)))??;for ly in 0..result.core.height{for lx in 0..result.core.width{output.set(result.core.x+lx,result.core.y+ly,result.pixels[ly*result.core.width+lx])?;}}committed.push(tile.id);}
    Ok((output,committed))
}

/// Renders exactly the `region` window of the frame already in display
/// orientation, returning a region-sized image.
///
/// Kernel sampling uses absolute frame coordinates and applies `border` against
/// the *whole* frame, so a directly-rendered region is byte-for-byte the same as
/// rendering the full frame and cropping it.  Every region tile is computed
/// before any pixel is published; a failure discards all of them.
pub fn render_region(image:&Image,region:Rect,tile_width:usize,tile_height:usize,halo:usize,border:BorderMode,kernel:Arc<dyn PixelKernel>,workers:usize,failures:FailureSchedule)->Result<(Image,Vec<usize>)>{
    if region.width==0||region.height==0{return Err(ColorPipeError::Render("region dimensions must be non-zero".into()));}
    if region.right()>image.width()||region.bottom()>image.height(){return Err(ColorPipeError::Render(format!("region {}x{}+{}+{} exceeds {}x{} frame",region.width,region.height,region.x,region.y,image.width(),image.height())));}
    if tile_width==0||tile_height==0{return Err(ColorPipeError::InvalidConfig("tile dimensions must be non-zero".into()));}
    if workers==0{return Err(ColorPipeError::InvalidConfig("worker count must be non-zero".into()));}
    if halo<kernel.radius(){return Err(ColorPipeError::Render(format!("halo {} is smaller than kernel radius {}",halo,kernel.radius())));}
    let tiles=region_tiles(image.width(),image.height(),region,tile_width,tile_height,halo)?;
    let mut map=run_tiles(image,&tiles,border,kernel,workers,failures)?;
    let mut output=Image::new(region.width,region.height,Rgba::TRANSPARENT)?;let mut committed=Vec::new();
    for tile in &tiles{let result=map.remove(&tile.id).ok_or_else(||ColorPipeError::Render(format!("missing tile result {}",tile.id)))??;for ly in 0..result.core.height{for lx in 0..result.core.width{output.set(result.core.x-region.x+lx,result.core.y-region.y+ly,result.pixels[ly*result.core.width+lx])?;}}committed.push(tile.id);}
    Ok((output,committed))
}

/// Tiles the requested display region. `halo` never reaches outside the whole
/// frame, so clamp/mirror/transparent borders are evaluated on the full picture.
pub fn region_tiles(image_width:usize,image_height:usize,region:Rect,tile_width:usize,tile_height:usize,halo:usize)->Result<Vec<TileSpec>>{
    if region.width==0||region.height==0{return Err(ColorPipeError::Render("region dimensions must be non-zero".into()));}
    if region.right()>image_width||region.bottom()>image_height{return Err(ColorPipeError::Render("region exceeds frame".into()));}
    if tile_width==0||tile_height==0{return Err(ColorPipeError::InvalidConfig("tile dimensions must be non-zero".into()));}
    let cols=region.width.div_ceil(tile_width);let rows=region.height.div_ceil(tile_height);let count=cols.checked_mul(rows).ok_or_else(||ColorPipeError::InvalidConfig("tile count overflow".into()))?;
    let mut tiles=Vec::with_capacity(count);
    for row in 0..rows{for col in 0..cols{
        let x=region.x+col*tile_width;let y=region.y+row*tile_height;
        let width=tile_width.min(region.right()-x);let height=tile_height.min(region.bottom()-y);
        let sx=x.saturating_sub(halo);let sy=y.saturating_sub(halo);
        let sr=(x+width).saturating_add(halo).min(image_width);let sb=(y+height).saturating_add(halo).min(image_height);
        tiles.push(TileSpec{id:row*cols+col,core:Rect{x,y,width,height},sample:Rect{x:sx,y:sy,width:sr-sx,height:sb-sy},core_offset_x:x-sx,core_offset_y:y-sy});
    }}
    Ok(tiles)
}

fn run_tiles(image:&Image,tiles:&[TileSpec],border:BorderMode,kernel:Arc<dyn PixelKernel>,workers:usize,failures:FailureSchedule)->Result<BTreeMap<usize,Result<TileResult>>>{
    let input=Arc::new(image.clone());let queue=Arc::new(Mutex::new(tiles.iter().cloned().rev().collect::<Vec<_>>()));let results:Arc<Mutex<BTreeMap<usize,Result<TileResult>>>>=Arc::new(Mutex::new(BTreeMap::new()));let failures=Arc::new(failures.normalized());
    thread::scope(|scope|{for _ in 0..workers.min(tiles.len()).max(1){let input=Arc::clone(&input);let queue=Arc::clone(&queue);let results=Arc::clone(&results);let kernel=Arc::clone(&kernel);let failures=Arc::clone(&failures);scope.spawn(move||loop{let tile={queue.lock().unwrap().pop()};let Some(tile)=tile else{break};let result=if failures.should_fail(tile.id){Err(ColorPipeError::InjectedFailure{tile_id:tile.id})}else{render_tile(&input,&tile,border,kernel.as_ref())};results.lock().unwrap().insert(tile.id,result);});}});
    Arc::try_unwrap(results).map_err(|_|ColorPipeError::Render("worker result ownership leak".into())).map(|m|m.into_inner().unwrap())
}

fn render_tile(image:&Image,tile:&TileSpec,border:BorderMode,kernel:&dyn PixelKernel)->Result<TileResult>{let mut pixels=Vec::with_capacity(tile.core.width*tile.core.height);for y in tile.core.y..tile.core.bottom(){for x in tile.core.x..tile.core.right(){let sample=|sx:isize,sy:isize|sample_border(image,sx,sy,border);pixels.push(kernel.apply(&sample,x as isize,y as isize));}}Ok(TileResult{id:tile.id,core:tile.core,pixels})}

pub fn sample_border(image:&Image,x:isize,y:isize,border:BorderMode)->Rgba{let map=|v:isize,n:usize|->Option<usize>{match border{BorderMode::Transparent=>if v<0||v>=n as isize{None}else{Some(v as usize)},BorderMode::Clamp=>Some(v.clamp(0,n as isize-1)as usize),BorderMode::Mirror=>{if n==1{return Some(0)}let period=2*(n as isize-1);let q=v.rem_euclid(period);Some(if q<n as isize{q as usize}else{(period-q)as usize})}}};match(map(x,image.width()),map(y,image.height())){(Some(x),Some(y))=>image.get(x,y).unwrap(),_=>Rgba::TRANSPARENT}}

#[cfg(test)]mod tests{use super::*;#[test]fn non_divisible_cover(){let p=TilePlan::new(7,5,3,2,1).unwrap();p.validate_cover().unwrap();assert_eq!(p.tiles.len(),9);assert_eq!(p.tiles.last().unwrap().core,Rect{x:6,y:4,width:1,height:1});}#[test]fn tile_identity_equals_input(){let pixels=(0..35).map(|i|Rgba::new(i as f32/35.0,0.2,0.4,1.0)).collect();let image=Image::from_pixels(7,5,pixels).unwrap();let p=TilePlan::new(7,5,3,2,0).unwrap();let(out,_)=render_tiled(&image,&p,BorderMode::Clamp,Arc::new(IdentityKernel),4,FailureSchedule::default()).unwrap();assert_eq!(out,image);}#[test]fn mirror_coordinates(){let image=Image::from_pixels(2,1,vec![Rgba::BLACK,Rgba::WHITE]).unwrap();assert_eq!(sample_border(&image,-1,0,BorderMode::Mirror),Rgba::WHITE);assert_eq!(sample_border(&image,2,0,BorderMode::Mirror),Rgba::BLACK);}#[test]fn failure_prevents_partial_publish(){let image=Image::new(4,4,Rgba::WHITE).unwrap();let p=TilePlan::new(4,4,2,2,0).unwrap();let e=render_tiled(&image,&p,BorderMode::Clamp,Arc::new(IdentityKernel),2,FailureSchedule{fail_before_tiles:vec![2]});assert!(matches!(e,Err(ColorPipeError::InjectedFailure{tile_id:2})));}}
