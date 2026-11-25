use crate::color::{ColorProfile, ColorTransform, GamutMap, TransferFn};
use crate::error::{ColorPipeError, Result};
use crate::pixel::{AlphaMode, Image, Rgba};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendMode { Normal, Multiply, Screen, Darken, Lighten }

#[derive(Debug, Clone)]
pub struct Layer {
    pub image: Image,
    pub profile: ColorProfile,
    pub alpha_mode: AlphaMode,
    pub opacity: f32,
    pub blend: BlendMode,
    pub offset_x: isize,
    pub offset_y: isize,
}

impl Layer {
    pub fn validate(&self)->Result<()> {
        self.profile.validate()?;
        if !self.opacity.is_finite() || !(0.0..=1.0).contains(&self.opacity){return Err(ColorPipeError::InvalidConfig("layer opacity must be in 0..=1".into()));}
        Ok(())
    }
}

pub fn source_over(foreground:Rgba,background:Rgba)->Result<Rgba>{
    foreground.validate()?;background.validate()?;
    let f=foreground.premultiply();let b=background.premultiply();
    let inverse=1.0-f.a;
    Ok(Rgba::new(f.r+b.r*inverse,f.g+b.g*inverse,f.b+b.b*inverse,f.a+b.a*inverse).unpremultiply())
}

pub fn source_over_premultiplied(f:Rgba,b:Rgba)->Result<Rgba>{
    f.validate()?;b.validate()?;
    if f.r.abs()>f.a+1e-6||f.g.abs()>f.a+1e-6||f.b.abs()>f.a+1e-6{return Err(ColorPipeError::InvalidPixel("foreground is not premultiplied".into()));}
    let inverse=1.0-f.a;Ok(Rgba::new(f.r+b.r*inverse,f.g+b.g*inverse,f.b+b.b*inverse,f.a+b.a*inverse).canonical(AlphaMode::Premultiplied))
}

pub fn blend_source_over(foreground:Rgba,background:Rgba,mode:BlendMode)->Result<Rgba>{
    foreground.validate()?;background.validate()?;
    if mode==BlendMode::Normal{return source_over(foreground,background);}
    let blend_rgb=[blend_channel(foreground.r,background.r,mode),blend_channel(foreground.g,background.g,mode),blend_channel(foreground.b,background.b,mode)];
    let af=foreground.a;let ab=background.a;let ao=af+ab-af*ab;
    if ao==0.0{return Ok(Rgba::TRANSPARENT);}
    let mut out=[0.0;3];let cf=[foreground.r,foreground.g,foreground.b];let cb=[background.r,background.g,background.b];
    for i in 0..3{let premul=(1.0-af)*ab*cb[i]+(1.0-ab)*af*cf[i]+af*ab*blend_rgb[i];out[i]=premul/ao;}
    Ok(Rgba::new(out[0],out[1],out[2],ao))
}

fn blend_channel(f:f32,b:f32,mode:BlendMode)->f32{match mode{BlendMode::Normal=>f,BlendMode::Multiply=>f*b,BlendMode::Screen=>f+b-f*b,BlendMode::Darken=>f.min(b),BlendMode::Lighten=>f.max(b)}}

pub fn composite_layers(width:usize,height:usize,layers:&[Layer],working:ColorProfile,gamut:GamutMap)->Result<Image>{
    if layers.is_empty(){return Image::new(width,height,Rgba::TRANSPARENT);}
    let mut output=Image::new(width,height,Rgba::TRANSPARENT)?;
    for layer in layers{
        layer.validate()?;
        let linear_working=ColorProfile{transfer:TransferFn::Linear,..working};
        let transform=ColorTransform::new(layer.profile,linear_working)?;
        for sy in 0..layer.image.height(){
            let dy=sy as isize+layer.offset_y;if dy<0||dy>=height as isize{continue;}
            for sx in 0..layer.image.width(){
                let dx=sx as isize+layer.offset_x;if dx<0||dx>=width as isize{continue;}
                let mut src=layer.image.get(sx,sy)?;
                if layer.alpha_mode==AlphaMode::Premultiplied{src=src.unpremultiply();}
                let linear=transform.convert_encoded(src.rgb64(),gamut);
                src=src.with_rgb64(linear);src.a*=layer.opacity;
                let dst=output.get(dx as usize,dy as usize)?;
                output.set(dx as usize,dy as usize,blend_source_over(src,dst,layer.blend)?)?;
            }
        }
    }
    Ok(output)
}

#[cfg(test)]mod tests{use super::*;#[test]fn half_white_over_black_is_linear_half(){let p=source_over(Rgba::new(1.0,1.0,1.0,0.5),Rgba::BLACK).unwrap();assert!((p.r-0.5).abs()<1e-6);assert_eq!(p.a,1.0);}#[test]fn hidden_transparent_rgb_has_no_effect(){let a=source_over(Rgba::new(1.0,0.0,1.0,0.0),Rgba::new(0.2,0.3,0.4,0.5)).unwrap();let b=source_over(Rgba::TRANSPARENT,Rgba::new(0.2,0.3,0.4,0.5)).unwrap();assert_eq!(a,b);}#[test]fn screen_is_lighter(){let p=blend_source_over(Rgba::new(0.4,0.4,0.4,1.0),Rgba::new(0.5,0.5,0.5,1.0),BlendMode::Screen).unwrap();assert!(p.r>0.5);}}
