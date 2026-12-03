use crate::config::Precision;
use crate::error::{ColorPipeError,Result};
use crate::pixel::{dequantize_u16,dequantize_u8,quantize_u16,quantize_u8,AlphaMode,Image,Rgba};

#[derive(Debug,Clone,Copy,PartialEq,Eq)]pub enum PortableFormat{Ppm,Pam}

/// PPM/PAM samples are always straight (non-premultiplied) color. A premultiplied
/// image is converted to straight exactly once at this boundary, so encoding and
/// later decoding never apply alpha a second time.
pub fn encode_portable(image:&Image,format:PortableFormat,precision:Precision)->Result<Vec<u8>>{
    let straight=if image.alpha_mode()==AlphaMode::Premultiplied{image.to_straight()}else{image.clone()};
    encode_straight(&straight,format,precision)
}

fn encode_straight(image:&Image,format:PortableFormat,precision:Precision)->Result<Vec<u8>>{
    match(format,precision){(PortableFormat::Ppm,Precision::U8)=>encode_ppm(image,false),(PortableFormat::Ppm,Precision::U16)=>encode_ppm(image,true),(PortableFormat::Pam,Precision::U8)=>encode_pam(image,false),(PortableFormat::Pam,Precision::U16)=>encode_pam(image,true),(_,Precision::F32)=>Err(ColorPipeError::Encode("portable pixmaps do not support f32 samples".into()))}
}

fn encode_ppm(image:&Image,u16_samples:bool)->Result<Vec<u8>>{
    let max=if u16_samples{65535}else{255};let mut out=format!("P6\n{} {}\n{}\n",image.width(),image.height(),max).into_bytes();
    if u16_samples{out.reserve(image.len()*6);for p in image.pixels(){for v in[p.r,p.g,p.b]{out.extend_from_slice(&quantize_u16(v).to_be_bytes());}}}else{out.reserve(image.len()*3);for p in image.pixels(){out.extend_from_slice(&[quantize_u8(p.r),quantize_u8(p.g),quantize_u8(p.b)]);}}
    Ok(out)
}

fn encode_pam(image:&Image,u16_samples:bool)->Result<Vec<u8>>{
    let max=if u16_samples{65535}else{255};let mut out=format!("P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL {}\nTUPLTYPE RGB_ALPHA\nENDHDR\n",image.width(),image.height(),max).into_bytes();
    if u16_samples{out.reserve(image.len()*8);for p in image.pixels(){for v in[p.r,p.g,p.b,p.a]{out.extend_from_slice(&quantize_u16(v).to_be_bytes());}}}else{out.reserve(image.len()*4);for p in image.pixels(){out.extend_from_slice(&[quantize_u8(p.r),quantize_u8(p.g),quantize_u8(p.b),quantize_u8(p.a)]);}}
    Ok(out)
}

pub fn decode_portable(bytes:&[u8],max_pixels:usize)->Result<(Image,PortableFormat,Precision)>{
    if bytes.starts_with(b"P6"){decode_ppm(bytes,max_pixels)}else if bytes.starts_with(b"P7"){decode_pam(bytes,max_pixels)}else{Err(ColorPipeError::Decode("expected P6 or P7 magic".into()))}
}

fn decode_ppm(bytes:&[u8],max_pixels:usize)->Result<(Image,PortableFormat,Precision)>{
    let mut scan=TokenScanner::new(bytes);if scan.token()?!=b"P6"{return Err(ColorPipeError::Decode("invalid PPM magic".into()));}
    let width=parse_usize(scan.token()?,"width")?;let height=parse_usize(scan.token()?,"height")?;let max=parse_usize(scan.token()?,"maxval")?;
    let precision=match max{255=>Precision::U8,65535=>Precision::U16,_=>return Err(ColorPipeError::Decode("PPM MAXVAL must be 255 or 65535".into()))};
    let pixels=checked_pixels(width,height,max_pixels)?;let bytes_per_sample=if max==255{1}else{2};let expected=pixels.checked_mul(3*bytes_per_sample).ok_or_else(||ColorPipeError::Decode("raster size overflow".into()))?;let raster=scan.raster_after_required_separator()?;
    if raster.len()!=expected{return Err(ColorPipeError::Decode(format!("PPM raster has {} bytes, expected {expected}",raster.len())));}
    let mut out=Vec::with_capacity(pixels);if max==255{for c in raster.chunks_exact(3){out.push(Rgba::new(dequantize_u8(c[0]),dequantize_u8(c[1]),dequantize_u8(c[2]),1.0));}}else{for c in raster.chunks_exact(6){out.push(Rgba::new(dequantize_u16(u16::from_be_bytes([c[0],c[1]])),dequantize_u16(u16::from_be_bytes([c[2],c[3]])),dequantize_u16(u16::from_be_bytes([c[4],c[5]])),1.0));}}
    Ok((Image::from_pixels(width,height,out)?,PortableFormat::Ppm,precision))
}

fn decode_pam(bytes:&[u8],max_pixels:usize)->Result<(Image,PortableFormat,Precision)>{
    let (header,raster)=split_pam_header(bytes)?;let text=std::str::from_utf8(header).map_err(|_|ColorPipeError::Decode("PAM header is not UTF-8".into()))?;let mut width=None;let mut height=None;let mut depth=None;let mut maxval=None;let mut tuple=None;
    for raw in text.lines().skip(1){let line=raw.split('#').next().unwrap_or("").trim();if line.is_empty()||line=="ENDHDR"{continue;}let mut parts=line.split_ascii_whitespace();let key=parts.next().unwrap();let value=parts.next().ok_or_else(||ColorPipeError::Decode(format!("missing PAM value for {key}")))?;if parts.next().is_some(){return Err(ColorPipeError::Decode(format!("extra PAM value for {key}")));}match key{"WIDTH"=>width=Some(parse_str_usize(value,"width")?),"HEIGHT"=>height=Some(parse_str_usize(value,"height")?),"DEPTH"=>depth=Some(parse_str_usize(value,"depth")?),"MAXVAL"=>maxval=Some(parse_str_usize(value,"maxval")?),"TUPLTYPE"=>tuple=Some(value.to_owned()),_=>return Err(ColorPipeError::Decode(format!("unknown PAM field {key}")))}}
    let(width,height,depth,maxval)=(width.ok_or_else(||ColorPipeError::Decode("missing PAM WIDTH".into()))?,height.ok_or_else(||ColorPipeError::Decode("missing PAM HEIGHT".into()))?,depth.ok_or_else(||ColorPipeError::Decode("missing PAM DEPTH".into()))?,maxval.ok_or_else(||ColorPipeError::Decode("missing PAM MAXVAL".into()))?);
    if depth!=4||tuple.as_deref()!=Some("RGB_ALPHA"){return Err(ColorPipeError::Decode("PAM must be DEPTH 4 RGB_ALPHA".into()));}let precision=match maxval{255=>Precision::U8,65535=>Precision::U16,_=>return Err(ColorPipeError::Decode("PAM MAXVAL must be 255 or 65535".into()))};let pixels=checked_pixels(width,height,max_pixels)?;let bps=if maxval==255{1}else{2};let expected=pixels.checked_mul(4*bps).ok_or_else(||ColorPipeError::Decode("raster size overflow".into()))?;if raster.len()!=expected{return Err(ColorPipeError::Decode(format!("PAM raster has {} bytes, expected {expected}",raster.len())));}
    let mut out=Vec::with_capacity(pixels);if bps==1{for c in raster.chunks_exact(4){out.push(Rgba::new(dequantize_u8(c[0]),dequantize_u8(c[1]),dequantize_u8(c[2]),dequantize_u8(c[3])));}}else{for c in raster.chunks_exact(8){let v=|i|dequantize_u16(u16::from_be_bytes([c[i],c[i+1]]));out.push(Rgba::new(v(0),v(2),v(4),v(6)));}}
    Ok((Image::from_pixels(width,height,out)?,PortableFormat::Pam,precision))
}

fn split_pam_header(bytes:&[u8])->Result<(&[u8],&[u8])>{let marker=b"ENDHDR\n";let pos=bytes.windows(marker.len()).position(|w|w==marker).ok_or_else(||ColorPipeError::Decode("PAM ENDHDR not found".into()))?;let end=pos+marker.len();Ok((&bytes[..end],&bytes[end..]))}
fn checked_pixels(width:usize,height:usize,max_pixels:usize)->Result<usize>{if width==0||height==0{return Err(ColorPipeError::Decode("image dimensions must be non-zero".into()));}let n=width.checked_mul(height).ok_or_else(||ColorPipeError::Decode("pixel count overflow".into()))?;if n>max_pixels{return Err(ColorPipeError::ResourceLimit{resource:"decoded pixels",limit:max_pixels,requested:n});}Ok(n)}
fn parse_usize(bytes:&[u8],label:&str)->Result<usize>{let s=std::str::from_utf8(bytes).map_err(|_|ColorPipeError::Decode(format!("{label} is not ASCII")))?;parse_str_usize(s,label)}
fn parse_str_usize(s:&str,label:&str)->Result<usize>{s.parse().map_err(|_|ColorPipeError::Decode(format!("invalid {label}")))}

struct TokenScanner<'a>{bytes:&'a[u8],pos:usize,last_delimiter:Option<usize>}
impl<'a>TokenScanner<'a>{fn new(bytes:&'a[u8])->Self{Self{bytes,pos:0,last_delimiter:None}}fn skip_ws_comments(&mut self){loop{while self.pos<self.bytes.len()&&self.bytes[self.pos].is_ascii_whitespace(){self.pos+=1;}if self.pos<self.bytes.len()&&self.bytes[self.pos]==b'#'{while self.pos<self.bytes.len()&&self.bytes[self.pos]!=b'\n'{self.pos+=1;}continue;}break;}}fn token(&mut self)->Result<&'a[u8]>{self.skip_ws_comments();let start=self.pos;while self.pos<self.bytes.len()&&!self.bytes[self.pos].is_ascii_whitespace()&&self.bytes[self.pos]!=b'#'{self.pos+=1;}if start==self.pos{return Err(ColorPipeError::Decode("expected header token".into()));}self.last_delimiter=Some(self.pos);Ok(&self.bytes[start..self.pos])}fn raster_after_required_separator(&self)->Result<&'a[u8]>{let pos=self.last_delimiter.ok_or_else(||ColorPipeError::Decode("header has no final token".into()))?;if pos>=self.bytes.len()||!self.bytes[pos].is_ascii_whitespace(){return Err(ColorPipeError::Decode("header is not separated from raster".into()));}let end=if self.bytes[pos]==b'\r'&&self.bytes.get(pos+1)==Some(&b'\n'){pos+2}else{pos+1};Ok(&self.bytes[end..])}}

#[cfg(test)]mod tests{use super::*;use crate::pixel::AlphaMode;#[test]fn pam_round_trip_preserves_alpha(){let image=Image::from_pixels(2,1,vec![Rgba::new(0.2,0.4,0.6,0.3),Rgba::WHITE]).unwrap();let bytes=encode_portable(&image,PortableFormat::Pam,Precision::U16).unwrap();let(decoded,format,precision)=decode_portable(&bytes,10).unwrap();assert_eq!(format,PortableFormat::Pam);assert_eq!(precision,Precision::U16);assert!((decoded.get(0,0).unwrap().a-0.3).abs()<2e-5);}#[test]fn ppm_allows_comments(){let mut bytes=b"P6\n# hello\n1 1\n255\n".to_vec();bytes.extend_from_slice(&[10,20,30]);assert!(decode_portable(&bytes,1).is_ok());}#[test]fn limit_before_allocation(){let bytes=b"P6\n100 100\n255\n";assert!(matches!(decode_portable(bytes,10),Err(ColorPipeError::ResourceLimit{..})));}
#[test]fn premultiplied_encode_does_not_reapply_alpha(){let straight=Rgba::new(0.8,0.4,0.2,0.5);let premul=Image::from_pixels_represented(1,1,vec![straight.premultiply()],AlphaMode::Premultiplied).unwrap();let straight_image=Image::from_pixels(1,1,vec![straight]).unwrap();// Both must serialize the same straight samples: alpha is applied exactly once.
let a=encode_portable(&premul,PortableFormat::Pam,Precision::U16).unwrap();let b=encode_portable(&straight_image,PortableFormat::Pam,Precision::U16).unwrap();assert_eq!(a,b);let(decoded,_,_)=decode_portable(&a,1).unwrap();assert_eq!(decoded.alpha_mode(),AlphaMode::Straight);let q=decoded.get(0,0).unwrap();assert!((q.r-straight.r).abs()<2e-5&&(q.a-straight.a).abs()<2e-5);}
#[test]fn premultiplied_transparent_black_encodes_as_zero(){let image=Image::from_pixels_represented(1,1,vec![Rgba::TRANSPARENT],AlphaMode::Premultiplied).unwrap();let bytes=encode_portable(&image,PortableFormat::Pam,Precision::U8).unwrap();assert!(bytes.ends_with(&[0,0,0,0]));}}
