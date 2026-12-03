//! Deliberately scalar f64 reference operations.  These functions do not call
//! the optimized tile or compositor paths and are suitable as an oracle for
//! synthetic workloads.
use crate::color::{ColorProfile,Matrix3,TransferFn};
use crate::error::Result;
use crate::pixel::{Image,Rgba};
use crate::tile::{sample_border,BorderMode};

pub fn convert_pixel_f64(rgb:[f64;3],source:ColorProfile,destination:ColorProfile)->Result<[f64;3]>{let src=source.rgb_to_xyz()?;let dst=destination.xyz_to_rgb()?;let linear=rgb.map(|v|source.transfer.decode(v));let target=dst.mul(src).mul_vec(linear);Ok(target.map(|v|destination.transfer.encode(v)))}

pub fn source_over_f64(f:Rgba,b:Rgba)->Rgba{let af=f.a as f64;let ab=b.a as f64;let ao=af+ab*(1.0-af);if ao==0.0{return Rgba::TRANSPARENT;}let c=|cf:f32,cb:f32|((cf as f64*af+cb as f64*ab*(1.0-af))/ao)as f32;Rgba::new(c(f.r,b.r),c(f.g,b.g),c(f.b,b.b),ao as f32)}

/// Scalar whole-frame evaluation of an arbitrary ordered stage composition.
/// This drives [`Stage::apply`] directly against [`sample_border`], never the
/// tile planner, so it is an independent oracle for tiled staged rendering.
pub fn staged_whole_frame(image:&Image,filter:&dyn crate::tile::Stage,border:BorderMode)->Result<Image>{
    let mut out=Image::new(image.width(),image.height(),Rgba::TRANSPARENT)?;
    let sample=|x:isize,y:isize|Ok(sample_border(image,x,y,border));
    for y in 0..image.height(){for x in 0..image.width(){out.set(x,y,filter.apply(&sample,x as isize,y as isize)?)?;}}
    Ok(out)
}

/// Independent scalar oracle for a chain of box blurs with the given radii.
/// It re-implements the nested averaging arithmetic rather than calling the
/// tile kernels, so agreement with the tiled path is meaningful.
pub fn blur_chain_whole_frame(image:&Image,radii:&[usize],border:BorderMode)->Result<Image>{
    let mut out=Image::new(image.width(),image.height(),Rgba::TRANSPARENT)?;
    for y in 0..image.height(){for x in 0..image.width(){
        let p=blur_chain_pixel(image,radii,0,x as isize,y as isize,border);
        out.set(x,y,p)?;
    }}
    Ok(out)
}

fn blur_chain_pixel(image:&Image,radii:&[usize],level:usize,x:isize,y:isize,border:BorderMode)->Rgba{
    if level==radii.len(){return sample_border(image,x,y,border);}
    let r=radii[level] as isize;let mut s=[0.0f64;4];let mut n=0.0;
    for dy in -r..=r{for dx in -r..=r{let p=blur_chain_pixel(image,radii,level+1,x+dx,y+dy,border);s[0]+=p.r as f64;s[1]+=p.g as f64;s[2]+=p.b as f64;s[3]+=p.a as f64;n+=1.0;}}
    Rgba::new((s[0]/n)as f32,(s[1]/n)as f32,(s[2]/n)as f32,(s[3]/n)as f32)
}

pub fn blur_whole_frame(image:&Image,radius:usize,border:BorderMode)->Result<Image>{let mut out=Image::new(image.width(),image.height(),Rgba::TRANSPARENT)?;let r=radius as isize;for y in 0..image.height(){for x in 0..image.width(){let mut s=[0.0f64;4];let mut n=0.0;for dy in-r..=r{for dx in-r..=r{let p=sample_border(image,x as isize+dx,y as isize+dy,border);s[0]+=p.r as f64;s[1]+=p.g as f64;s[2]+=p.b as f64;s[3]+=p.a as f64;n+=1.0;}}out.set(x,y,Rgba::new((s[0]/n)as f32,(s[1]/n)as f32,(s[2]/n)as f32,(s[3]/n)as f32))?;}}Ok(out)}

pub fn max_abs_error(a:&Image,b:&Image)->Result<f64>{if a.width()!=b.width()||a.height()!=b.height(){return Err(crate::error::ColorPipeError::InvalidImage("reference dimensions differ".into()));}let mut max=0.0f64;for(pa,pb)in a.pixels().iter().zip(b.pixels()){for(x,y)in[(pa.r,pb.r),(pa.g,pb.g),(pa.b,pb.b),(pa.a,pb.a)]{max=max.max((x as f64-y as f64).abs());}}Ok(max)}

pub fn matrix_condition_proxy(m:Matrix3)->Result<f64>{let inv=m.inverse()?;let norm=|x:Matrix3|x.m.iter().map(|r|r.iter().map(|v|v.abs()).sum::<f64>()).fold(0.0,f64::max);Ok(norm(m)*norm(inv))}

pub fn linear_profile(profile:ColorProfile)->ColorProfile{ColorProfile{transfer:TransferFn::Linear,..profile}}

#[cfg(test)]mod tests{use super::*;use crate::composite::source_over;#[test]fn compositor_matches_reference(){let f=Rgba::new(0.8,0.1,0.3,0.37);let b=Rgba::new(0.2,0.5,0.9,0.62);let a=source_over(f,b).unwrap();let r=source_over_f64(f,b);for(x,y)in[(a.r,r.r),(a.g,r.g),(a.b,r.b),(a.a,r.a)]{assert!((x-y).abs()<1e-6);}}}
