//! Deliberately scalar f64 reference operations.  These functions do not call
//! the optimized tile or compositor paths and are suitable as an oracle for
//! synthetic workloads.
use crate::color::{ColorProfile,Matrix3,TransferFn};
use crate::error::Result;
use crate::pixel::{AlphaMode,Image,Rgba};
use crate::tile::{sample_border,BorderMode};

pub fn convert_pixel_f64(rgb:[f64;3],source:ColorProfile,destination:ColorProfile)->Result<[f64;3]>{let src=source.rgb_to_xyz()?;let dst=destination.xyz_to_rgb()?;let linear=rgb.map(|v|source.transfer.decode(v));let target=dst.mul(src).mul_vec(linear);Ok(target.map(|v|destination.transfer.encode(v)))}

pub fn source_over_f64(f:Rgba,b:Rgba)->Rgba{let af=f.a as f64;let ab=b.a as f64;let ao=af+ab*(1.0-af);if ao==0.0{return Rgba::TRANSPARENT;}let c=|cf:f32,cb:f32|((cf as f64*af+cb as f64*ab*(1.0-af))/ao)as f32;Rgba::new(c(f.r,b.r),c(f.g,b.g),c(f.b,b.b),ao as f32)}

/// Scalar whole-frame blur. Blurring is defined on straight components, so a
/// premultiplied input is converted once at the entry and the result is returned
/// in the same declared representation, keeping it equivalent to the straight
/// reference for every representation.
pub fn blur_whole_frame(image:&Image,radius:usize,border:BorderMode)->Result<Image>{let representation=image.alpha_mode();let straight=if representation==AlphaMode::Premultiplied{image.to_straight()}else{image.clone()};let mut out=Image::new(straight.width(),straight.height(),Rgba::TRANSPARENT)?;let r=radius as isize;for y in 0..straight.height(){for x in 0..straight.width(){let mut s=[0.0f64;4];let mut n=0.0;for dy in-r..=r{for dx in-r..=r{let p=sample_border(&straight,x as isize+dx,y as isize+dy,border);s[0]+=p.r as f64;s[1]+=p.g as f64;s[2]+=p.b as f64;s[3]+=p.a as f64;n+=1.0;}}out.set(x,y,Rgba::new((s[0]/n)as f32,(s[1]/n)as f32,(s[2]/n)as f32,(s[3]/n)as f32))?;}}Ok(out.to_representation(representation))}

/// Compare two images regardless of their declared representation: both are
/// viewed as straight pixels before measuring.
pub fn max_abs_error(a:&Image,b:&Image)->Result<f64>{if a.width()!=b.width()||a.height()!=b.height(){return Err(crate::error::ColorPipeError::InvalidImage("reference dimensions differ".into()));}let sa=a.to_straight();let sb=b.to_straight();let mut max=0.0f64;for(pa,pb)in sa.pixels().iter().zip(sb.pixels()){for(x,y)in[(pa.r,pb.r),(pa.g,pb.g),(pa.b,pb.b),(pa.a,pb.a)]{max=max.max((x as f64-y as f64).abs());}}Ok(max)}

pub fn matrix_condition_proxy(m:Matrix3)->Result<f64>{let inv=m.inverse()?;let norm=|x:Matrix3|x.m.iter().map(|r|r.iter().map(|v|v.abs()).sum::<f64>()).fold(0.0,f64::max);Ok(norm(m)*norm(inv))}

pub fn linear_profile(profile:ColorProfile)->ColorProfile{ColorProfile{transfer:TransferFn::Linear,..profile}}

#[cfg(test)]mod tests{use super::*;use crate::composite::source_over;#[test]fn compositor_matches_reference(){let f=Rgba::new(0.8,0.1,0.3,0.37);let b=Rgba::new(0.2,0.5,0.9,0.62);let a=source_over(f,b).unwrap();let r=source_over_f64(f,b);for(x,y)in[(a.r,r.r),(a.g,r.g),(a.b,r.b),(a.a,r.a)]{assert!((x-y).abs()<1e-6);}}}
