use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::config::Precision;
use crate::error::{ColorPipeError,Result};
use crate::pixel::{dequantize_u16,dequantize_u8,quantize_u16,quantize_u8,Image,Rgba};

#[derive(Debug,Clone,Copy,PartialEq,Eq)]pub enum PortableFormat{Ppm,Pam}

/// A conservative caller-side default for [`encode_portable_to_writer`]:
/// one megabyte per encoded row, i.e. 349 525 eight-bit or 174 762
/// sixteen-bit PAM pixels.
pub const DEFAULT_MAX_ROW_BYTES:usize=1<<20;

/// Encodes an image into a complete in-memory raster.
///
/// This is the convenience form of the streaming encoder: it drives exactly
/// the same row writer into a `Vec` sink, so its bytes are identical to
/// [`encode_portable_to_writer`] with an unbounded row cap.
pub fn encode_portable(image:&Image,format:PortableFormat,precision:Precision)->Result<Vec<u8>>{
    let mut out=Vec::new();
    encode_portable_to_writer(&mut out,image,format,precision,usize::MAX)?;
    Ok(out)
}

/// Streams a PPM/PAM raster to any [`Write`] sink one scan line at a time.
///
/// Only one encoded row is buffered, and `max_row_bytes` bounds that buffer
/// before the header is emitted: if the declared width needs more than the
/// limit the call fails with [`ColorPipeError::ResourceLimit`] and nothing is
/// written.  Sixteen-bit samples are emitted big-endian, as the portable
/// formats require.
///
/// # Interrupted output
///
/// The header declares the full dimensions up front and every decoder in
/// this module requires the raster to have exactly `width * height * depth`
/// samples.  If the writer fails part-way through, the bytes already written
/// are therefore a truncated raster that no decoder can accept as a complete
/// image.  For a filesystem target that must not even expose a partial file
/// at a final path, use [`encode_portable_to_file_atomic`].
pub fn encode_portable_to_writer<W:Write>(writer:W,image:&Image,format:PortableFormat,precision:Precision,max_row_bytes:usize)->Result<()>{
    let mut encoder=PortableRowWriter::new(writer,format,precision,image.width(),image.height(),max_row_bytes)?;
    for row in image.rows(){encoder.write_row(row)?;}
    encoder.finish()
}

/// Writes a PPM/PAM file through a uniquely named temporary sibling and
/// renames it into place only after the whole raster has been written.
///
/// A failed or interrupted encode removes the temporary file, so `path`
/// either keeps its previous contents or receives a complete, decodable
/// raster.  The bytes are identical to [`encode_portable`] for the same
/// image, format, and precision.
pub fn encode_portable_to_file_atomic(path:&Path,image:&Image,format:PortableFormat,precision:Precision,max_row_bytes:usize)->Result<()>{
    let parent=path.parent().unwrap_or_else(||Path::new("."));
    let name=path.file_name().ok_or_else(||ColorPipeError::Encode("output path has no file name".into()))?;
    static TEMP_SEQ:AtomicU64=AtomicU64::new(0);
    let seq=TEMP_SEQ.fetch_add(1,Ordering::Relaxed);
    let temp=parent.join(format!(".{}.{}.{}.tmp",name.to_string_lossy(),std::process::id(),seq));
    let encoded=(||->Result<()>{let file=File::create(&temp).map_err(write_error)?;encode_portable_to_writer(file,image,format,precision,max_row_bytes)})();
    match encoded{
        Ok(())=>fs::rename(&temp,path).map_err(|e|{let _=fs::remove_file(&temp);write_error(e)}),
        Err(e)=>{let _=fs::remove_file(&temp);Err(e)}
    }
}

/// Incremental PPM/PAM row encoder.
///
/// Constructing it validates the format, precision, dimensions, and row cap
/// and writes the header.  Feed exactly `height` rows through [`Self::write_row`]
/// and then call [`Self::finish`].  The encoder owns no image and keeps a
/// single scratch buffer whose capacity is the encoded row size, so peak
/// memory is independent of image height.
pub struct PortableRowWriter<W:Write>{
    writer:W,
    format:PortableFormat,
    channels:usize,
    bytes_per_sample:usize,
    width:usize,
    height:usize,
    rows_written:usize,
    scratch:Vec<u8>,
}

impl<W:Write> PortableRowWriter<W>{
    /// Creates a row writer and emits the format header.
    ///
    /// `max_row_bytes` is checked against `width * channels * bytes_per_sample`
    /// before any allocation or write.  A non-zero image is required because
    /// portable rasters cannot express a zero dimension.
    pub fn new(writer:W,format:PortableFormat,precision:Precision,width:usize,height:usize,max_row_bytes:usize)->Result<Self>{
        if width==0||height==0{return Err(ColorPipeError::Encode("portable image dimensions must be non-zero".into()));}
        let(channels,bytes_per_sample)=match(format,precision){
            (PortableFormat::Ppm,Precision::U8)=>(3,1),(PortableFormat::Ppm,Precision::U16)=>(3,2),
            (PortableFormat::Pam,Precision::U8)=>(4,1),(PortableFormat::Pam,Precision::U16)=>(4,2),
            (_,Precision::F32)=>return Err(ColorPipeError::Encode("portable pixmaps do not support f32 samples".into())),
        };
        let row_bytes=width.checked_mul(channels*bytes_per_sample).ok_or_else(||ColorPipeError::Encode("portable row size overflow".into()))?;
        if row_bytes>max_row_bytes{return Err(ColorPipeError::ResourceLimit{resource:"portable row bytes",limit:max_row_bytes,requested:row_bytes});}
        let header=portable_header(format,width,height,precision);
        let mut writer=writer;
        writer.write_all(&header).map_err(write_error)?;
        Ok(Self{writer,format,channels,bytes_per_sample,width,height,rows_written:0,scratch:Vec::with_capacity(row_bytes)})
    }

    /// Encodes and writes one completed scan line.
    ///
    /// `row` must contain exactly the declared width.  More than `height`
    /// calls are rejected rather than silently appended.
    pub fn write_row(&mut self,row:&[Rgba])->Result<()>{
        if row.len()!=self.width{return Err(ColorPipeError::Encode(format!("row has {} pixels, expected {}",row.len(),self.width)));}
        if self.rows_written>=self.height{return Err(ColorPipeError::Encode("too many rows for the declared height".into()));}
        let u16_samples=self.bytes_per_sample==2;
        self.scratch.clear();
        for p in row{
            for &v in[p.r,p.g,p.b,p.a][..self.channels].iter(){
                if u16_samples{self.scratch.extend_from_slice(&quantize_u16(v).to_be_bytes());}
                else{self.scratch.push(quantize_u8(v));}
            }
        }
        debug_assert_eq!(self.scratch.len(),self.row_bytes());
        self.writer.write_all(&self.scratch).map_err(write_error)?;
        self.rows_written+=1;
        Ok(())
    }

    /// Verifies that every declared row was written and flushes the sink.
    ///
    /// Consuming `self` makes the completion check impossible to skip by
    /// accident; however a truncated writer remains harmless without it,
    /// because a partial raster cannot satisfy the decoder's exact-length
    /// check.
    pub fn finish(mut self)->Result<()>{
        if self.rows_written!=self.height{return Err(ColorPipeError::Encode(format!("incomplete raster: wrote {} of {} rows",self.rows_written,self.height)));}
        self.writer.flush().map_err(write_error)
    }

    /// The format this writer emits.
    pub fn format(&self)->PortableFormat{self.format}
    /// Number of rows written so far.
    pub fn rows_written(&self)->usize{self.rows_written}
    /// The encoded size of one row, in bytes.
    pub fn row_bytes(&self)->usize{self.width*self.channels*self.bytes_per_sample}
    /// Capacity of the only image-sized scratch buffer this writer owns.
    pub fn buffered_bytes(&self)->usize{self.scratch.capacity()}
}

fn portable_header(format:PortableFormat,width:usize,height:usize,precision:Precision)->Vec<u8>{
    let max=match precision{Precision::U16=>65535,Precision::U8=>255,Precision::F32=>255};
    match format{
        PortableFormat::Ppm=>format!("P6\n{} {}\n{}\n",width,height,max).into_bytes(),
        PortableFormat::Pam=>format!("P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL {}\nTUPLTYPE RGB_ALPHA\nENDHDR\n",width,height,max).into_bytes(),
    }
}

fn write_error(error:std::io::Error)->ColorPipeError{ColorPipeError::Encode(format!("portable write failed: {error}"))}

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

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use std::cell::Cell;
    use std::io;

    fn gradient(width: usize, height: usize) -> Image {
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                pixels.push(Rgba::new(
                    x as f32 / (width.max(2) - 1) as f32,
                    y as f32 / (height.max(2) - 1) as f32,
                    ((x + y) % 17) as f32 / 16.0,
                    ((x * 3 + y) % 7) as f32 / 6.0,
                ));
            }
        }
        Image::from_pixels(width, height, pixels).unwrap()
    }

    #[test]
    fn streaming_is_byte_identical_to_in_memory_encoding() {
        let image = gradient(37, 23);
        for format in [PortableFormat::Ppm, PortableFormat::Pam] {
            for precision in [Precision::U8, Precision::U16] {
                let expected = encode_portable(&image, format, precision).unwrap();
                let mut streamed = Vec::new();
                encode_portable_to_writer(&mut streamed, &image, format, precision, usize::MAX).unwrap();
                assert_eq!(streamed, expected, "{format:?} {precision:?}");
            }
        }
    }

    #[test]
    fn sixteen_bit_samples_are_big_endian_after_header() {
        let image = Image::from_pixels(1, 1, vec![Rgba::new(1.0, 0.0, 0.5, 1.0)]).unwrap();
        let bytes = encode_portable(&image, PortableFormat::Ppm, Precision::U16).unwrap();
        let raster = bytes.strip_prefix(b"P6\n1 1\n65535\n").unwrap();
        assert_eq!(raster, &[0xff, 0xff, 0x00, 0x00, 0x80, 0x00]);
        let pam = encode_portable(&image, PortableFormat::Pam, Precision::U16).unwrap();
        let raster = pam.strip_prefix(b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 4\nMAXVAL 65535\nTUPLTYPE RGB_ALPHA\nENDHDR\n").unwrap();
        assert_eq!(raster, &[0xff, 0xff, 0x00, 0x00, 0x80, 0x00, 0xff, 0xff]);
    }

    #[test]
    fn row_cap_is_enforced_before_any_write() {
        let image = gradient(5, 4);
        let mut sink = Vec::new();
        let row = 5 * 4 * 2;
        let error = encode_portable_to_writer(&mut sink, &image, PortableFormat::Pam, Precision::U16, row - 1).unwrap_err();
        match error {
            ColorPipeError::ResourceLimit { resource, limit, requested } => {
                assert_eq!(resource, "portable row bytes");
                assert_eq!(limit, row - 1);
                assert_eq!(requested, row);
            }
            other => panic!("unexpected error {other:?}"),
        }
        assert!(sink.is_empty(), "header must not be written when the row cap fails");
    }

    #[test]
    fn writer_owns_only_one_row_of_scratch() {
        let image = gradient(31, 9);
        let mut sink = Vec::new();
        let mut writer = PortableRowWriter::new(&mut sink, PortableFormat::Pam, Precision::U16, 31, 9, usize::MAX).unwrap();
        assert_eq!(writer.row_bytes(), 31 * 4 * 2);
        assert!(writer.buffered_bytes() <= writer.row_bytes());
        for row in image.rows() {
            writer.write_row(row).unwrap();
        }
        assert_eq!(writer.rows_written(), 9);
        writer.finish().unwrap();
    }

    #[test]
    fn incomplete_or_overlong_row_streams_are_rejected() {
        let image = gradient(4, 3);
        let rows: Vec<_> = image.rows().map(<[Rgba]>::to_vec).collect();

        let mut sink = Vec::new();
        let mut writer = PortableRowWriter::new(&mut sink, PortableFormat::Ppm, Precision::U8, 4, 3, usize::MAX).unwrap();
        assert!(matches!(writer.write_row(&image.pixels()[..3]), Err(ColorPipeError::Encode(_))));
        writer.write_row(&rows[0]).unwrap();
        assert!(matches!(writer.finish(), Err(ColorPipeError::Encode(_))), "one of three rows is incomplete");

        let mut sink = Vec::new();
        let mut writer = PortableRowWriter::new(&mut sink, PortableFormat::Ppm, Precision::U8, 4, 3, usize::MAX).unwrap();
        for _ in 0..3 {
            writer.write_row(&rows[0]).unwrap();
        }
        assert!(matches!(writer.write_row(&rows[0]), Err(ColorPipeError::Encode(_))));
        writer.finish().unwrap();
    }

    #[test]
    fn truncated_write_is_not_a_decodable_image() {
        struct PartialSink { limit: usize, buffer: Vec<u8> }
        impl Write for PartialSink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let take = (self.limit - self.buffer.len()).min(buf.len());
                self.buffer.extend_from_slice(&buf[..take]);
                if take < buf.len() { return Err(io::Error::other("interrupted")); }
                Ok(take)
            }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }
        let image = gradient(6, 5);
        let expected = encode_portable(&image, PortableFormat::Pam, Precision::U16).unwrap();
        let cut = expected.len() - 10;
        let mut sink = PartialSink { limit: cut, buffer: Vec::new() };
        assert!(encode_portable_to_writer(&mut sink, &image, PortableFormat::Pam, Precision::U16, usize::MAX).is_err());
        assert_eq!(sink.buffer, expected[..cut], "prefix of the complete raster was written");
        assert!(decode_portable(&sink.buffer, 100).is_err(), "a truncated raster must not decode");
    }

    #[test]
    fn atomic_file_keeps_previous_contents_on_failure() {
        let dir = std::env::temp_dir().join(format!("colorpipe-atomic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("out.pam");
        std::fs::write(&target, b"previous contents").unwrap();
        let image = gradient(8, 4);
        // A cap smaller than the row fails before anything is written.
        let row = 8 * 4 * 2;
        assert!(encode_portable_to_file_atomic(&target, &image, PortableFormat::Pam, Precision::U16, row - 1).is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"previous contents");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "temporary file must be removed");

        encode_portable_to_file_atomic(&target, &image, PortableFormat::Pam, Precision::U16, usize::MAX).unwrap();
        let written = std::fs::read(&target).unwrap();
        assert_eq!(written, encode_portable(&image, PortableFormat::Pam, Precision::U16).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
