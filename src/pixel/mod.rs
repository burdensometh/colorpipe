use crate::error::{ColorPipeError, Result};
use crate::orient::Orientation;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMode { Straight, Premultiplied }
impl AlphaMode {
    pub fn tag(self) -> u8 { match self { Self::Straight => 0, Self::Premultiplied => 1 } }
    pub fn from_tag(tag:u8)->Result<Self>{match tag{0=>Ok(Self::Straight),1=>Ok(Self::Premultiplied),v=>Err(ColorPipeError::Decode(format!("invalid alpha mode {v}")))}}
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rgba { pub r:f32, pub g:f32, pub b:f32, pub a:f32 }
impl Rgba {
    pub const TRANSPARENT:Self=Self{r:0.0,g:0.0,b:0.0,a:0.0};
    pub const BLACK:Self=Self{r:0.0,g:0.0,b:0.0,a:1.0};
    pub const WHITE:Self=Self{r:1.0,g:1.0,b:1.0,a:1.0};
    pub const fn new(r:f32,g:f32,b:f32,a:f32)->Self{Self{r,g,b,a}}
    pub fn validate(self)->Result<()> {
        if ![self.r,self.g,self.b,self.a].iter().all(|v|v.is_finite()){return Err(ColorPipeError::InvalidPixel("component is not finite".into()));}
        if !(0.0..=1.0).contains(&self.a){return Err(ColorPipeError::InvalidPixel("alpha is outside 0..=1".into()));}
        Ok(())
    }
    pub fn rgb64(self)->[f64;3]{[self.r as f64,self.g as f64,self.b as f64]}
    pub fn with_rgb64(self,rgb:[f64;3])->Self{Self{r:rgb[0] as f32,g:rgb[1] as f32,b:rgb[2] as f32,a:self.a}}
    pub fn premultiply(self)->Self{Self{r:self.r*self.a,g:self.g*self.a,b:self.b*self.a,a:self.a}}
    pub fn unpremultiply(self)->Self{if self.a<=0.0{Self::TRANSPARENT}else{Self{r:self.r/self.a,g:self.g/self.a,b:self.b/self.a,a:self.a}}}
    pub fn canonical(self,mode:AlphaMode)->Self{match mode{AlphaMode::Straight=>if self.a==0.0{Self::TRANSPARENT}else{self},AlphaMode::Premultiplied=>{let mut p=self;p.r=p.r.clamp(-p.a,p.a);p.g=p.g.clamp(-p.a,p.a);p.b=p.b.clamp(-p.a,p.a);if p.a==0.0{Self::TRANSPARENT}else{p}}}}
}

#[derive(Debug, Clone, PartialEq)]
pub struct Image { width:usize,height:usize,pixels:Vec<Rgba> }
impl Image {
    pub fn new(width:usize,height:usize,fill:Rgba)->Result<Self>{
        fill.validate()?; let count=width.checked_mul(height).ok_or_else(||ColorPipeError::InvalidImage("dimensions overflow".into()))?;
        if width==0||height==0{return Err(ColorPipeError::InvalidImage("dimensions must be non-zero".into()));}
        Ok(Self{width,height,pixels:vec![fill;count]})
    }
    pub fn from_pixels(width:usize,height:usize,pixels:Vec<Rgba>)->Result<Self>{
        let count=width.checked_mul(height).ok_or_else(||ColorPipeError::InvalidImage("dimensions overflow".into()))?;
        if width==0||height==0||pixels.len()!=count{return Err(ColorPipeError::InvalidImage(format!("expected {count} pixels, got {}",pixels.len())));}
        for p in &pixels{p.validate()?;} Ok(Self{width,height,pixels})
    }
    pub fn width(&self)->usize{self.width} pub fn height(&self)->usize{self.height} pub fn len(&self)->usize{self.pixels.len()} pub fn is_empty(&self)->bool{self.pixels.is_empty()}
    pub fn pixels(&self)->&[Rgba]{&self.pixels} pub fn pixels_mut(&mut self)->&mut[Rgba]{&mut self.pixels}
    pub fn index(&self,x:usize,y:usize)->Result<usize>{if x>=self.width||y>=self.height{return Err(ColorPipeError::InvalidImage(format!("coordinate ({x},{y}) outside {}x{}",self.width,self.height)));}Ok(y*self.width+x)}
    pub fn get(&self,x:usize,y:usize)->Result<Rgba>{Ok(self.pixels[self.index(x,y)?])}
    pub fn set(&mut self,x:usize,y:usize,p:Rgba)->Result<()>{p.validate()?;let i=self.index(x,y)?;self.pixels[i]=p;Ok(())}
    pub fn rows(&self)->impl Iterator<Item=&[Rgba]>{self.pixels.chunks(self.width)}
    /// Applies a stored-to-display [`Orientation`], copying every component
    /// verbatim. Quarter turns exchange the width and height; the returned
    /// image is the displayed frame, ready for tiling.
    pub fn oriented(&self,orientation:Orientation)->Result<Self>{
        let(dw,dh)=orientation.rotated_size(self.width,self.height);
        let mut pixels=Vec::with_capacity(self.pixels.len());
        for y in 0..dh{for x in 0..dw{let(sx,sy)=orientation.source_coord(x,y,self.width,self.height);pixels.push(self.pixels[sy*self.width+sx]);}}
        Ok(Self{width:dw,height:dh,pixels})
    }
    /// Extracts the `width x height` window whose top-left corner is `(x, y)`.
    /// The window must lie entirely inside the image; the copy does not modify
    /// any component value, so transparent/reduced-alpha pixels survive intact.
    pub fn crop(&self,x:usize,y:usize,width:usize,height:usize)->Result<Self>{
        if width==0||height==0{return Err(ColorPipeError::InvalidImage("crop dimensions must be non-zero".into()));}
        let right=x.checked_add(width).ok_or_else(||ColorPipeError::InvalidImage("crop width overflow".into()))?;
        let bottom=y.checked_add(height).ok_or_else(||ColorPipeError::InvalidImage("crop height overflow".into()))?;
        if right>self.width||bottom>self.height{return Err(ColorPipeError::InvalidImage(format!("crop window {x},{y} {width}x{height} outside {}x{}",self.width,self.height)));}
        let mut pixels=Vec::with_capacity(width*height);
        for row in y..bottom{pixels.extend_from_slice(&self.pixels[row*self.width+x..row*self.width+right]);}
        Ok(Self{width,height,pixels})
    }
}

pub fn quantize_u8(v:f32)->u8{(v.clamp(0.0,1.0) as f64*255.0).round_ties_even() as u8}
pub fn quantize_u16(v:f32)->u16{(v.clamp(0.0,1.0) as f64*65535.0).round_ties_even() as u16}
pub fn dequantize_u8(v:u8)->f32{v as f32/255.0}
pub fn dequantize_u16(v:u16)->f32{v as f32/65535.0}

#[cfg(test)]mod tests{use super::*;use crate::orient::Orientation;
#[test]fn transparent_is_canonical(){let p=Rgba::new(1.0,0.2,0.3,0.0);assert_eq!(p.premultiply(),Rgba::TRANSPARENT);assert_eq!(p.unpremultiply(),Rgba::TRANSPARENT);}
#[test]fn image_checks_shape(){assert!(Image::from_pixels(2,2,vec![Rgba::BLACK;3]).is_err());}
#[test]fn quantization_endpoints(){assert_eq!(quantize_u8(0.0),0);assert_eq!(quantize_u8(1.0),255);assert_eq!(quantize_u16(1.0),65535);}
#[test]fn rotate_preserves_hidden_transparent_color(){let hidden=Rgba::new(0.9,0.1,0.4,0.0);let image=Image::from_pixels(2,1,vec![hidden,Rgba::WHITE]).unwrap();let turned=image.oriented(Orientation::Rotate90).unwrap();assert_eq!(turned.width(),1);assert_eq!(turned.height(),2);assert_eq!(turned.get(0,0).unwrap(),hidden);assert_eq!(turned.pixels()[1],Rgba::WHITE);}
#[test]fn crop_window_is_a_verbatim_copy(){let image=Image::from_pixels(4,3,vec![Rgba::new(0.1,0.2,0.3,0.0);12]).unwrap();let window=image.crop(1,1,2,2).unwrap();assert_eq!(window.get(0,0).unwrap(),Rgba::new(0.1,0.2,0.3,0.0));assert!(image.crop(3,0,2,1).is_err());}
#[test]fn quarter_turn_is_self_inverse_across_four_turns(){let pixels=(0..12).map(|i|Rgba::new(i as f32,0.5,0.25,1.0)).collect();let image=Image::from_pixels(4,3,pixels).unwrap();let mut turned=image.clone();for _ in 0..4{turned=turned.oriented(Orientation::Rotate90).unwrap();}assert_eq!(turned,image);}
}
