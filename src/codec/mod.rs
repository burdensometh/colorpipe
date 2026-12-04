use crate::config::Precision;
use crate::dither::{quantize_alpha,quantize_rgb,quantize_rgb_tiled,DitherMode};
use crate::error::{ColorPipeError,Result};
use crate::pixel::{dequantize_u16,dequantize_u8,Image,Rgba};
use crate::tile::FailureSchedule;

#[derive(Debug,Clone,Copy,PartialEq,Eq)]pub enum PortableFormat{Ppm,Pam}

/// Historical encoding entry point.  Dithering is off, so the bytes are exactly
/// those produced before dithering existed.
pub fn encode_portable(image:&Image,format:PortableFormat,precision:Precision)->Result<Vec<u8>>{
    encode_portable_dithered(image,format,precision,DitherMode::Off)
}

/// Encode with an explicit dither mode.  Dithering affects only the encoded
/// output-gamut RGB samples; alpha is quantized independently and is
/// byte-identical to the undithered encoding.
pub fn encode_portable_dithered(image:&Image,format:PortableFormat,precision:Precision, dither:DitherMode)->Result<Vec<u8>>{
    let rgb=quantize_rgb(image,precision,dither)?;
    let alpha=quantize_alpha(image,precision)?;
    let u16_samples=match precision{Precision::U8=>false,Precision::U16=>true,Precision::F32=>return Err(ColorPipeError::Encode("portable pixmaps do not support f32 samples".into()))};
    write_portable(image,format,u16_samples,&rgb,&alpha)
}

/// Tile-partitioned encoding.  The dither schedule is the whole-image raster
/// scan; `tile_width`, `tile_height` and `workers` describe how the samples are
/// partitioned for parallel publication.  `failures` injects tile failures; on
/// any failure nothing is written and the error state is discarded, so a retry
/// cannot double-apply diffusion.  The bytes are identical to
/// [`encode_portable_dithered`] for every worker count.
pub fn encode_portable_tiled(image:&Image,format:PortableFormat,precision:Precision,dither:DitherMode,tile_width:usize,tile_height:usize,workers:usize,failures:FailureSchedule)->Result<Vec<u8>>{
    let rgb=quantize_rgb_tiled(image,precision,dither,tile_width,tile_height,workers,failures)?;
    let alpha=quantize_alpha(image,precision)?;
    let u16_samples=match precision{Precision::U8=>false,Precision::U16=>true,Precision::F32=>return Err(ColorPipeError::Encode("portable pixmaps do not support f32 samples".into()))};
    write_portable(image,format,u16_samples,&rgb,&alpha)
}

fn write_portable(image:&Image,format:PortableFormat,u16_samples:bool,rgb:&[[u16;3]],alpha:&[u16])->Result<Vec<u8>>{
    match format{PortableFormat::Ppm=>write_ppm(image,u16_samples,rgb),PortableFormat::Pam=>write_pam(image,u16_samples,rgb,alpha)}
}

fn write_ppm(image:&Image,u16_samples:bool,rgb:&[[u16;3]])->Result<Vec<u8>>{
    let max=if u16_samples{65535}else{255};let mut out=format!("P6\n{} {}\n{}\n",image.width(),image.height(),max).into_bytes();
    if u16_samples{out.reserve(image.len()*6);for p in rgb{for &v in p{out.extend_from_slice(&v.to_be_bytes());}}}else{out.reserve(image.len()*3);for p in rgb{out.extend_from_slice(&[p[0] as u8,p[1] as u8,p[2] as u8]);}}
    Ok(out)
}

fn write_pam(image:&Image,u16_samples:bool,rgb:&[[u16;3]],alpha:&[u16])->Result<Vec<u8>>{
    let max=if u16_samples{65535}else{255};let mut out=format!("P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL {}\nTUPLTYPE RGB_ALPHA\nENDHDR\n",image.width(),image.height(),max).into_bytes();
    if u16_samples{out.reserve(image.len()*8);for (p,a) in rgb.iter().zip(alpha){for &v in p{out.extend_from_slice(&v.to_be_bytes());}out.extend_from_slice(&a.to_be_bytes());}}else{out.reserve(image.len()*4);for (p,a) in rgb.iter().zip(alpha){out.extend_from_slice(&[p[0] as u8,p[1] as u8,p[2] as u8,*a as u8]);}}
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

#[cfg(test)]mod tests{use super::*;#[test]fn pam_round_trip_preserves_alpha(){let image=Image::from_pixels(2,1,vec![Rgba::new(0.2,0.4,0.6,0.3),Rgba::WHITE]).unwrap();let bytes=encode_portable(&image,PortableFormat::Pam,Precision::U16).unwrap();let(decoded,format,precision)=decode_portable(&bytes,10).unwrap();assert_eq!(format,PortableFormat::Pam);assert_eq!(precision,Precision::U16);assert!((decoded.get(0,0).unwrap().a-0.3).abs()<2e-5);}#[test]fn ppm_allows_comments(){let mut bytes=b"P6\n# hello\n1 1\n255\n".to_vec();bytes.extend_from_slice(&[10,20,30]);assert!(decode_portable(&bytes,1).is_ok());}#[test]fn limit_before_allocation(){let bytes=b"P6\n100 100\n255\n";assert!(matches!(decode_portable(bytes,10),Err(ColorPipeError::ResourceLimit{..})));}}
