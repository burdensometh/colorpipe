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

/// Infallible single-stage pixel kernel.  Kept for backwards compatibility;
/// every built-in kernel also implements [`Stage`], and [`ComposedFilter`]
/// provides the multi-stage, fallible path.
pub trait PixelKernel:Send+Sync{
    fn radius(&self)->usize;
    fn apply(&self,sample:&dyn Fn(isize,isize)->Rgba,x:isize,y:isize)->Rgba;
    /// Optional declaration of the border rule this kernel expects.  A
    /// composed filter rejects stages whose declarations disagree, and
    /// `render` rejects a declaration that disagrees with the plan.
    fn border(&self)->Option<BorderMode>{None}
}

#[derive(Debug,Clone,Copy)]pub struct IdentityKernel;
impl PixelKernel for IdentityKernel{fn radius(&self)->usize{0}fn apply(&self,sample:&dyn Fn(isize,isize)->Rgba,x:isize,y:isize)->Rgba{sample(x,y)}}

#[derive(Debug,Clone,Copy)]pub struct BoxBlur{pub radius:usize}
impl PixelKernel for BoxBlur{
    fn radius(&self)->usize{self.radius}
    fn apply(&self,sample:&dyn Fn(isize,isize)->Rgba,x:isize,y:isize)->Rgba{box_blur_pixel(self.radius,sample,x,y)}
}

fn box_blur_pixel(radius:usize,sample:&dyn Fn(isize,isize)->Rgba,x:isize,y:isize)->Rgba{
    let r=radius as isize;let mut sum=[0.0f64;4];let mut n=0.0;
    for dy in -r..=r{for dx in -r..=r{let p=sample(x+dx,y+dy);sum[0]+=p.r as f64;sum[1]+=p.g as f64;sum[2]+=p.b as f64;sum[3]+=p.a as f64;n+=1.0;}}
    Rgba::new((sum[0]/n)as f32,(sum[1]/n)as f32,(sum[2]/n)as f32,(sum[3]/n)as f32)
}

/// Fallible stage of a multi-stage filter.
///
/// A stage declares how many pixels (`radius`) it may read around the output
/// coordinate it produces.  The sample closure follows the same contract as
/// [`PixelKernel::apply`] but may itself fail, which lets a failure in any
/// stage abort the whole render instead of publishing a partial frame.
pub trait Stage:Send+Sync{
    fn radius(&self)->usize;
    fn border(&self)->Option<BorderMode>{None}
    fn apply(&self,sample:&dyn Fn(isize,isize)->Result<Rgba>,x:isize,y:isize)->Result<Rgba>;
}

/// Alias kept so callers can spell the stage trait after its role.
pub use Stage as StageKernel;

impl Stage for IdentityKernel{
    fn radius(&self)->usize{0}
    fn apply(&self,sample:&dyn Fn(isize,isize)->Result<Rgba>,x:isize,y:isize)->Result<Rgba>{sample(x,y)}
}
impl Stage for BoxBlur{
    fn radius(&self)->usize{self.radius}
    fn apply(&self,sample:&dyn Fn(isize,isize)->Result<Rgba>,x:isize,y:isize)->Result<Rgba>{
        let r=self.radius as isize;let mut sum=[0.0f64;4];let mut n=0.0;
        for dy in -r..=r{for dx in -r..=r{let p=sample(x+dx,y+dy)?;sum[0]+=p.r as f64;sum[1]+=p.g as f64;sum[2]+=p.b as f64;sum[3]+=p.a as f64;n+=1.0;}}
        Ok(Rgba::new((sum[0]/n)as f32,(sum[1]/n)as f32,(sum[2]/n)as f32,(sum[3]/n)as f32))
    }
}

/// A deterministic ordered composition of stages.
///
/// Stage `i` reads the output of stage `i-1`; the first stage reads the source
/// image.  The effective radius therefore composes as the sum of the stage
/// radii: to produce a core pixel, stage `i` needs an input halo of
/// `sum(radius[j] for j in i..n)`.  `ComposedFilter::apply` evaluates that
/// relationship directly (recursively) rather than assuming a fixed halo.
#[derive(Clone)]
pub struct ComposedFilter{
    stages:Vec<Arc<dyn Stage>>,
    stage_failures:Vec<usize>,
    declared_border:Option<BorderMode>,
}

impl ComposedFilter{
    /// Builds a pipeline.  Stage border declarations must agree: a mirror rule
    /// and a transparent (or clamp) rule cannot be mixed inside one pipeline.
    pub fn new(stages:Vec<Arc<dyn Stage>>)->Result<Self>{
        if stages.is_empty(){return Err(ColorPipeError::InvalidConfig("a composed filter needs at least one stage".into()));}
        let mut declared:Option<BorderMode>=None;
        for (i,s) in stages.iter().enumerate(){
            if let Some(b)=s.border(){
                if let Some(previous)=declared{
                    if previous!=b{return Err(ColorPipeError::InvalidConfig(format!("stage {i} requests {:?} border but an earlier stage requests {:?}; border rules cannot be mixed",b,previous)));}
                }
                declared=Some(b);
            }
        }
        Ok(Self{stages,stage_failures:Vec::new(),declared_border:declared})
    }
    /// Marks stage indices as failing.  Any failure aborts the whole render;
    /// no tile is published.
    pub fn with_stage_failures(mut self,failures:Vec<usize>)->Self{self.stage_failures=failures;self.stage_failures.sort_unstable();self.stage_failures.dedup();self}
    pub fn stages(&self)->&[Arc<dyn Stage>]{&self.stages}
    pub fn stage_count(&self)->usize{self.stages.len()}
    pub fn stage_radius(&self,i:usize)->Option<usize>{self.stages.get(i).map(|s|s.radius())}
    pub fn stage_radii(&self)->Vec<usize>{self.stages.iter().map(|s|s.radius()).collect()}
    /// Halo of stage `i`'s input consumed to produce one final core pixel:
    /// `sum(radius[j] for j in i..n)`.
    pub fn stage_input_halo(&self,i:usize)->Option<usize>{
        if i>=self.stages.len(){return None;}
        Some(self.stages[i..].iter().map(|s|s.radius()).sum())
    }
    /// Halo every input of the pipeline needs around a final core pixel.
    pub fn required_halo(&self)->usize{self.stages.iter().map(|s|s.radius()).sum()}
    pub fn declared_border(&self)->Option<BorderMode>{self.declared_border}
    /// Effective radius of the whole composition.
    pub fn radius(&self)->usize{self.required_halo()}

    fn failing(&self,stage:usize)->bool{self.stage_failures.binary_search(&stage).is_ok()}

    fn eval(&self,level:usize,base:&dyn Fn(isize,isize)->Result<Rgba>,x:isize,y:isize)->Result<Rgba>{
        if level==0{return base(x,y);}
        let stage=level-1;
        if self.failing(stage){return Err(ColorPipeError::StageFailure{stage});}
        let previous=|px:isize,py:isize|self.eval(stage,base,px,py);
        self.stages[stage].apply(&previous,x,y)
    }
}

impl Stage for ComposedFilter{
    fn radius(&self)->usize{self.required_halo()}
    fn border(&self)->Option<BorderMode>{self.declared_border}
    fn apply(&self,sample:&dyn Fn(isize,isize)->Result<Rgba>,x:isize,y:isize)->Result<Rgba>{
        self.eval(self.stages.len(),sample,x,y)
    }
}

/// Convenience alias for the composed pipeline.
pub type FilterPipeline = ComposedFilter;

#[derive(Debug,Clone,Default)]
pub struct FailureSchedule{pub fail_before_tiles:Vec<usize>}
impl FailureSchedule{pub fn should_fail(&self,id:usize)->bool{self.fail_before_tiles.binary_search(&id).is_ok()}pub fn normalized(mut self)->Self{self.fail_before_tiles.sort_unstable();self.fail_before_tiles.dedup();self}}

#[derive(Debug,Clone)]pub struct TileResult{pub id:usize,pub core:Rect,pub pixels:Vec<Rgba>}

/// Renders a single infallible kernel over a tiled plan.
pub fn render_tiled(image:&Image,plan:&TilePlan,border:BorderMode,kernel:Arc<dyn PixelKernel>,workers:usize,failures:FailureSchedule)->Result<(Image,Vec<usize>)>{
    check_render_inputs(image,plan,workers,kernel.radius(),kernel.border(),border)?;
    let stage=Arc::new(DynKernelStage{inner:kernel}) as Arc<dyn Stage>;
    run_tiles(image,plan,border,stage,workers,failures)
}

/// Adapts an erased `Arc<dyn PixelKernel>` into a stage without wrapping.
struct DynKernelStage{inner:Arc<dyn PixelKernel>}
impl Stage for DynKernelStage{
    fn radius(&self)->usize{self.inner.radius()}
    fn border(&self)->Option<BorderMode>{self.inner.border()}
    fn apply(&self,sample:&dyn Fn(isize,isize)->Result<Rgba>,x:isize,y:isize)->Result<Rgba>{
        // Only reached from `render_tiled`, whose sampler is infallible, so the
        // adapter cannot hide a real error here.
        let infallible=|px:isize,py:isize|sample(px,py).unwrap_or(Rgba::TRANSPARENT);
        Ok(self.inner.apply(&infallible,x,y))
    }
}

/// Renders an ordered multi-stage filter over a tiled plan.
///
/// Every stage's halo is composed from the actual sampling relationship; the
/// plan must allow at least `filter.required_halo()` samples around each core.
/// Edge tiles still publish only their core pixels.  If any stage fails (or a
/// scheduled tile fails), nothing is returned.
pub fn render_tiled_staged(image:&Image,plan:&TilePlan,border:BorderMode,filter:Arc<dyn Stage>,workers:usize,failures:FailureSchedule)->Result<(Image,Vec<usize>)>{
    check_render_inputs(image,plan,workers,filter.radius(),filter.border(),border)?;
    run_tiles(image,plan,border,filter,workers,failures)
}

fn check_render_inputs(image:&Image,plan:&TilePlan,workers:usize,radius:usize,declared:Option<BorderMode>,border:BorderMode)->Result<()>{
    if image.width()!=plan.image_width||image.height()!=plan.image_height{return Err(ColorPipeError::Render("plan dimensions do not match image".into()));}
    if workers==0{return Err(ColorPipeError::InvalidConfig("worker count must be non-zero".into()));}
    if plan.halo<radius{return Err(ColorPipeError::Render(format!("halo {} is smaller than the composed filter radius {}",plan.halo,radius)));}
    if let Some(declared)=declared{
        if declared!=border{return Err(ColorPipeError::Render(format!("filter declares {:?} border but the plan renders with {:?}",declared,border)));}
    }
    plan.validate_cover()
}

fn run_tiles(image:&Image,plan:&TilePlan,border:BorderMode,filter:Arc<dyn Stage>,workers:usize,failures:FailureSchedule)->Result<(Image,Vec<usize>)>{
    let input=Arc::new(image.clone());
    let queue=Arc::new(Mutex::new(plan.tiles.iter().cloned().rev().collect::<Vec<_>>()));
    let results:Arc<Mutex<BTreeMap<usize,Result<TileResult>>>>=Arc::new(Mutex::new(BTreeMap::new()));
    let failures=Arc::new(failures.normalized());
    thread::scope(|scope|{
        for _ in 0..workers.min(plan.tiles.len()).max(1){
            let input=Arc::clone(&input);let queue=Arc::clone(&queue);let results=Arc::clone(&results);let filter=Arc::clone(&filter);let failures=Arc::clone(&failures);
            scope.spawn(move||loop{
                let tile={queue.lock().unwrap().pop()};
                let Some(tile)=tile else{break};
                let result=if failures.should_fail(tile.id){Err(ColorPipeError::InjectedFailure{tile_id:tile.id})}else{render_stage_tile(&input,&tile,border,filter.as_ref())};
                results.lock().unwrap().insert(tile.id,result);
            });
        }
    });
    let mut map=Arc::try_unwrap(results).map_err(|_|ColorPipeError::Render("worker result ownership leak".into()))?.into_inner().unwrap();
    // Publication happens only after every tile (and therefore every stage of
    // every tile) has succeeded.  A single error aborts before anything is
    // returned to the caller, so a partial frame can never escape.
    let mut output=Image::new(image.width(),image.height(),Rgba::TRANSPARENT)?;let mut committed=Vec::new();
    for tile in &plan.tiles{
        let result=map.remove(&tile.id).ok_or_else(||ColorPipeError::Render(format!("missing tile result {}",tile.id)))??;
        if result.core!=tile.core{return Err(ColorPipeError::Render(format!("tile {} returned the wrong core rect",tile.id)));}
        if result.pixels.len()!=tile.core.width*tile.core.height{return Err(ColorPipeError::Render(format!("tile {} returned the wrong core pixel count",tile.id)));}
        // Edge tiles publish exactly their core; the sample halo stays private.
        for ly in 0..result.core.height{for lx in 0..result.core.width{output.set(result.core.x+lx,result.core.y+ly,result.pixels[ly*result.core.width+lx])?;}}
        committed.push(tile.id);
    }
    Ok((output,committed))
}

fn render_stage_tile(image:&Image,tile:&TileSpec,border:BorderMode,filter:&dyn Stage)->Result<TileResult>{
    let mut pixels=Vec::with_capacity(tile.core.width*tile.core.height);
    let sample=|sx:isize,sy:isize|Ok(sample_border(image,sx,sy,border));
    for y in tile.core.y..tile.core.bottom(){for x in tile.core.x..tile.core.right(){pixels.push(filter.apply(&sample,x as isize,y as isize)?);}}
    Ok(TileResult{id:tile.id,core:tile.core,pixels})
}

pub fn sample_border(image:&Image,x:isize,y:isize,border:BorderMode)->Rgba{let map=|v:isize,n:usize|->Option<usize>{match border{BorderMode::Transparent=>if v<0||v>=n as isize{None}else{Some(v as usize)},BorderMode::Clamp=>Some(v.clamp(0,n as isize-1)as usize),BorderMode::Mirror=>{if n==1{return Some(0)}let period=2*(n as isize-1);let q=v.rem_euclid(period);Some(if q<n as isize{q as usize}else{(period-q)as usize})}}};match(map(x,image.width()),map(y,image.height())){(Some(x),Some(y))=>image.get(x,y).unwrap(),_=>Rgba::TRANSPARENT}}

#[cfg(test)]mod tests{use super::*;
#[test]fn non_divisible_cover(){let p=TilePlan::new(7,5,3,2,1).unwrap();p.validate_cover().unwrap();assert_eq!(p.tiles.len(),9);assert_eq!(p.tiles.last().unwrap().core,Rect{x:6,y:4,width:1,height:1});}
#[test]fn tile_identity_equals_input(){let pixels=(0..35).map(|i|Rgba::new(i as f32/35.0,0.2,0.4,1.0)).collect();let image=Image::from_pixels(7,5,pixels).unwrap();let p=TilePlan::new(7,5,3,2,0).unwrap();let(out,_)=render_tiled(&image,&p,BorderMode::Clamp,Arc::new(IdentityKernel),4,FailureSchedule::default()).unwrap();assert_eq!(out,image);}
#[test]fn mirror_coordinates(){let image=Image::from_pixels(2,1,vec![Rgba::BLACK,Rgba::WHITE]).unwrap();assert_eq!(sample_border(&image,-1,0,BorderMode::Mirror),Rgba::WHITE);assert_eq!(sample_border(&image,2,0,BorderMode::Mirror),Rgba::BLACK);}
#[test]fn failure_prevents_partial_publish(){let image=Image::new(4,4,Rgba::WHITE).unwrap();let p=TilePlan::new(4,4,2,2,0).unwrap();let e=render_tiled(&image,&p,BorderMode::Clamp,Arc::new(IdentityKernel),2,FailureSchedule{fail_before_tiles:vec![2]});assert!(matches!(e,Err(ColorPipeError::InjectedFailure{tile_id:2})));}
#[test]fn composed_radius_is_the_sum_of_stage_radii(){let f=ComposedFilter::new(vec![Arc::new(BoxBlur{radius:1}),Arc::new(BoxBlur{radius:2}),Arc::new(IdentityKernel)]).unwrap();assert_eq!(f.stage_radii(),vec![1,2,0]);assert_eq!(f.required_halo(),3);assert_eq!(f.stage_input_halo(0),Some(3));assert_eq!(f.stage_input_halo(1),Some(2));assert_eq!(f.stage_input_halo(2),Some(0));}
#[test]fn mixed_borders_are_rejected(){
    struct Bordered{pub r:usize,pub b:BorderMode}
    impl Stage for Bordered{fn radius(&self)->usize{self.r}fn border(&self)->Option<BorderMode>{Some(self.b)}fn apply(&self,_:&dyn Fn(isize,isize)->Result<Rgba>,_:isize,_:isize)->Result<Rgba>{Ok(Rgba::TRANSPARENT)}}
    let mixed=ComposedFilter::new(vec![Arc::new(Bordered{r:1,b:BorderMode::Mirror}),Arc::new(Bordered{r:1,b:BorderMode::Transparent})]);
    assert!(matches!(mixed,Err(ColorPipeError::InvalidConfig(_))));
}
#[test]fn declared_border_must_match_the_plan(){let image=Image::new(4,4,Rgba::WHITE).unwrap();let p=TilePlan::new(4,4,4,4,1).unwrap();let f=ComposedFilter::new(vec![Arc::new(BorderStage{b:BorderMode::Mirror})]).unwrap();let e=render_tiled_staged(&image,&p,BorderMode::Transparent,Arc::new(f),1,FailureSchedule::default());assert!(matches!(e,Err(ColorPipeError::Render(_))));}
struct BorderStage{pub b:BorderMode}
impl Stage for BorderStage{fn radius(&self)->usize{1}fn border(&self)->Option<BorderMode>{Some(self.b)}fn apply(&self,sample:&dyn Fn(isize,isize)->Result<Rgba>,x:isize,y:isize)->Result<Rgba>{sample(x,y)}}
#[test]fn stage_failure_aborts_without_output(){let image=Image::new(6,6,Rgba::WHITE).unwrap();let p=TilePlan::new(6,6,3,3,1).unwrap();let f=ComposedFilter::new(vec![Arc::new(IdentityKernel),Arc::new(IdentityKernel)]).unwrap().with_stage_failures(vec![0]);let e=render_tiled_staged(&image,&p,BorderMode::Clamp,Arc::new(f),4,FailureSchedule::default());assert!(matches!(e,Err(ColorPipeError::StageFailure{stage:0})));}
}
