use crate::color::{ColorProfile, ColorTransform, GamutMap, TransferFn};
use crate::error::{ColorPipeError, Result};
use crate::pixel::{convert_pixel, AlphaMode, Image, Rgba};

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
    composite_layers_represented(width,height,layers,working,gamut,AlphaMode::Straight)
}

/// Composite layers and return the result declared as `output_mode`.
///
/// Every layer is normalized to straight pixels according to its *own*
/// [`Layer::alpha_mode`] declaration before blending, so layers may mix
/// representations independently. All blending accumulates in a straight
/// working-space accumulator and the output representation is applied exactly
/// once at this single exit. Alpha-zero pixels canonicalize to transparent
/// black in whichever representation is returned.
pub fn composite_layers_represented(width:usize,height:usize,layers:&[Layer],working:ColorProfile,gamut:GamutMap,output_mode:AlphaMode)->Result<Image>{
    if layers.is_empty(){return Image::new_represented(width,height,Rgba::TRANSPARENT,output_mode);}
    let mut output=Image::new(width,height,Rgba::TRANSPARENT)?;
    for layer in layers{
        layer.validate()?;
        let linear_working=ColorProfile{transfer:TransferFn::Linear,..working};
        let transform=ColorTransform::new(layer.profile,linear_working)?;
        for sy in 0..layer.image.height(){
            let dy=sy as isize+layer.offset_y;if dy<0||dy>=height as isize{continue;}
            for sx in 0..layer.image.width(){
                let dx=sx as isize+layer.offset_x;if dx<0||dx>=width as isize{continue;}
                // Normalize this layer's pixels using its own representation
                // declaration; blending below always operates on straight data.
                let mut src=convert_pixel(layer.image.get(sx,sy)?,layer.alpha_mode,AlphaMode::Straight);
                let linear=transform.convert_encoded(src.rgb64(),gamut);
                src=src.with_rgb64(linear);src.a*=layer.opacity;
                let dst=output.get(dx as usize,dy as usize)?;
                output.set(dx as usize,dy as usize,blend_source_over(src,dst,layer.blend)?)?;
            }
        }
    }
    // Single representation crossing for the whole composite result.
    Ok(output.to_representation(output_mode))
}

#[cfg(test)]mod tests{use super::*;#[test]fn half_white_over_black_is_linear_half(){let p=source_over(Rgba::new(1.0,1.0,1.0,0.5),Rgba::BLACK).unwrap();assert!((p.r-0.5).abs()<1e-6);assert_eq!(p.a,1.0);}#[test]fn hidden_transparent_rgb_has_no_effect(){let a=source_over(Rgba::new(1.0,0.0,1.0,0.0),Rgba::new(0.2,0.3,0.4,0.5)).unwrap();let b=source_over(Rgba::TRANSPARENT,Rgba::new(0.2,0.3,0.4,0.5)).unwrap();assert_eq!(a,b);}#[test]fn screen_is_lighter(){let p=blend_source_over(Rgba::new(0.4,0.4,0.4,1.0),Rgba::new(0.5,0.5,0.5,1.0),BlendMode::Screen).unwrap();assert!(p.r>0.5);}
fn solid_layer(mode:AlphaMode,r:f32,g:f32,b:f32,a:f32)->Layer{let pixel=if mode==AlphaMode::Premultiplied{Rgba::new(r*a,g*a,b*a,a)}else{Rgba::new(r,g,b,a)};Layer{image:Image::from_pixels_represented(1,1,vec![pixel],mode).unwrap(),profile:ColorProfile::linear_srgb(),alpha_mode:mode,opacity:1.0,blend:BlendMode::Normal,offset_x:0,offset_y:0}}
#[test]fn composite_returns_the_declared_representation(){let layers=vec![solid_layer(AlphaMode::Straight,0.8,0.4,0.2,0.5)];let working=ColorProfile::linear_srgb();let straight=composite_layers_represented(1,1,&layers,working,GamutMap::Clip,AlphaMode::Straight).unwrap();assert_eq!(straight.alpha_mode(),AlphaMode::Straight);let premul=composite_layers_represented(1,1,&layers,working,GamutMap::Clip,AlphaMode::Premultiplied).unwrap();assert_eq!(premul.alpha_mode(),AlphaMode::Premultiplied);// premultiplied result equals the straight result premultiplied exactly once
let expected=straight.get(0,0).unwrap().premultiply();assert_eq!(premul.get(0,0).unwrap(),expected);}
#[test]fn layers_mix_representations_independently(){let working=ColorProfile::linear_srgb();let layers=vec![solid_layer(AlphaMode::Straight,0.2,0.4,0.8,0.6),solid_layer(AlphaMode::Premultiplied,0.9,0.3,0.1,0.5)];let mixed=composite_layers_represented(1,1,&layers,working,GamutMap::Clip,AlphaMode::Straight).unwrap();let all_straight=vec![solid_layer(AlphaMode::Straight,0.2,0.4,0.8,0.6),solid_layer(AlphaMode::Straight,0.9,0.3,0.1,0.5)];let reference=composite_layers_represented(1,1,&all_straight,working,GamutMap::Clip,AlphaMode::Straight).unwrap();assert_eq!(mixed.pixels(),reference.pixels());}
#[test]fn empty_composite_is_transparent_black_in_either_representation(){let working=ColorProfile::linear_srgb();for mode in[AlphaMode::Straight,AlphaMode::Premultiplied]{let image=composite_layers_represented(2,2,&[],working,GamutMap::Clip,mode).unwrap();assert_eq!(image.alpha_mode(),mode);assert!(image.pixels().iter().all(|p|*p==Rgba::TRANSPARENT));}}
#[test]fn alpha_zero_composites_to_transparent_black(){let working=ColorProfile::linear_srgb();let layers=vec![solid_layer(AlphaMode::Premultiplied,0.7,0.2,0.5,0.0)];let premul=composite_layers_represented(1,1,&layers,working,GamutMap::Clip,AlphaMode::Premultiplied).unwrap();assert_eq!(premul.get(0,0).unwrap(),Rgba::TRANSPARENT);}}
