use std::sync::Arc;
use colorpipe::config::RenderConfig;
use colorpipe::error::ColorPipeError;
use colorpipe::incremental::IncrementalRenderer;
use colorpipe::pixel::{Image,Rgba};
use colorpipe::tile::{BorderMode,BoxBlur,FailureSchedule,Rect};
use colorpipe::ColorEngine;

const W:usize=19;
const H:usize=13;

fn pattern(width:usize,height:usize)->Image{let mut p=Vec::new();for y in 0..height{for x in 0..width{p.push(Rgba::new(((x*17+y*3)%31)as f32/30.0,((x*5+y*11)%29)as f32/28.0,((x+y*7)%23)as f32/22.0,((x*2+y*3)%10)as f32/9.0));}}Image::from_pixels(width,height,p).unwrap()}

fn config(border:BorderMode)->RenderConfig{RenderConfig{tile_width:7,tile_height:5,halo:2,workers:3,border,..Default::default()}}

fn engine(border:BorderMode)->ColorEngine{ColorEngine::new(config(border)).unwrap()}

fn blur()->Arc<BoxBlur>{Arc::new(BoxBlur{radius:2})}

fn repaint(image:&Image,dirty:Rect)->Image{let mut next=image.clone();for y in dirty.y..dirty.bottom(){for x in dirty.x..dirty.right(){let p=next.get(x,y).unwrap();next.set(x,y,Rgba::new(1.0-p.r,1.0-p.g,1.0-p.b,1.0-p.a)).unwrap();}}next}

fn bits(image:&Image)->Vec<u32>{image.pixels().iter().flat_map(|p|[p.r.to_bits(),p.g.to_bits(),p.b.to_bits(),p.a.to_bits()]).collect()}

#[test]
fn partial_update_matches_full_recompute(){
    let rects=[Rect{x:6,y:4,width:4,height:3},Rect{x:0,y:0,width:2,height:2},Rect{x:17,y:11,width:2,height:2},Rect{x:0,y:5,width:2,height:4}];
    for border in[BorderMode::Clamp,BorderMode::Mirror,BorderMode::Transparent]{
        for dirty in rects{
            let engine=engine(border);
            let image=pattern(W,H);
            let mut inc=IncrementalRenderer::new(&engine,&image,blur(),FailureSchedule::default()).unwrap();
            let next=repaint(&image,dirty);
            let receipt=inc.update(&engine,&next,dirty,blur(),FailureSchedule::default()).unwrap();
            let(full,full_receipt)=engine.render_kernel(&next,blur(),FailureSchedule::default()).unwrap();
            assert_eq!(bits(inc.output()),bits(&full),"border {border:?} dirty {dirty:?}");
            assert_eq!(receipt.pixel_crc32,full_receipt.pixel_crc32);
            assert_eq!(receipt.tile_count,full_receipt.tile_count);
        }
    }
}

#[test]
fn unaffected_pixels_keep_previous_bytes(){
    for border in[BorderMode::Clamp,BorderMode::Mirror,BorderMode::Transparent]{
        let engine=engine(border);
        let image=pattern(W,H);
        let mut inc=IncrementalRenderer::new(&engine,&image,blur(),FailureSchedule::default()).unwrap();
        let before=bits(inc.output());
        let dirty=Rect{x:6,y:4,width:4,height:3};
        let next=repaint(&image,dirty);
        inc.update(&engine,&next,dirty,blur(),FailureSchedule::default()).unwrap();
        let after=bits(inc.output());
        let affected=dirty.dilated(2,W,H);
        let mut changed_inside=false;
        for y in 0..H{for x in 0..W{
            let i=(y*W+x)*4;
            if affected.contains(x,y){changed_inside|=before[i..i+4]!=after[i..i+4];}
            else{assert_eq!(before[i..i+4],after[i..i+4],"pixel ({x},{y}) outside the affected region changed for {border:?}");}
        }}
        assert!(changed_inside,"update had no visible effect for {border:?}");
    }
}

#[test]
fn committed_tiles_cover_only_the_affected_region(){
    let engine=engine(BorderMode::Clamp);
    let image=pattern(W,H);
    let mut inc=IncrementalRenderer::new(&engine,&image,blur(),FailureSchedule::default()).unwrap();
    let dirty=Rect{x:6,y:4,width:4,height:3};
    let next=repaint(&image,dirty);
    let receipt=inc.update(&engine,&next,dirty,blur(),FailureSchedule::default()).unwrap();
    assert_eq!(receipt.committed_tiles,vec![0,1,3,4]);
    assert_eq!(receipt.tile_count,9);
}

#[test]
fn config_or_size_or_kernel_change_rejects_partial_reuse(){
    let engine=engine(BorderMode::Mirror);
    let image=pattern(W,H);
    let mut inc=IncrementalRenderer::new(&engine,&image,blur(),FailureSchedule::default()).unwrap();
    let before=bits(inc.output());
    let dirty=Rect{x:6,y:4,width:4,height:3};
    let next=repaint(&image,dirty);
    let other_tiles=ColorEngine::new(RenderConfig{tile_width:8,..config(BorderMode::Mirror)}).unwrap();
    assert!(matches!(inc.update(&other_tiles,&next,dirty,blur(),FailureSchedule::default()),Err(ColorPipeError::ReuseRejected(_))));
    let other_border=ColorEngine::new(config(BorderMode::Clamp)).unwrap();
    assert!(matches!(inc.update(&other_border,&next,dirty,blur(),FailureSchedule::default()),Err(ColorPipeError::ReuseRejected(_))));
    let bigger=pattern(W+1,H);
    assert!(matches!(inc.update(&engine,&bigger,dirty,blur(),FailureSchedule::default()),Err(ColorPipeError::ReuseRejected(_))));
    assert!(matches!(inc.update(&engine,&next,dirty,Arc::new(BoxBlur{radius:3}),FailureSchedule::default()),Err(ColorPipeError::ReuseRejected(_))));
    assert!(matches!(inc.update(&engine,&next,Rect{x:18,y:12,width:5,height:5},blur(),FailureSchedule::default()),Err(ColorPipeError::InvalidImage(_))));
    assert!(matches!(inc.update(&engine,&next,Rect{x:1,y:1,width:0,height:2},blur(),FailureSchedule::default()),Err(ColorPipeError::InvalidImage(_))));
    assert_eq!(bits(inc.output()),before,"rejections must not touch the committed frame");
}

#[test]
fn change_outside_dirty_rect_rejected(){
    let engine=engine(BorderMode::Clamp);
    let image=pattern(W,H);
    let mut inc=IncrementalRenderer::new(&engine,&image,blur(),FailureSchedule::default()).unwrap();
    let before=bits(inc.output());
    let dirty=Rect{x:6,y:4,width:4,height:3};
    let mut next=repaint(&image,dirty);
    next.set(0,0,Rgba::new(0.9,0.1,0.1,1.0)).unwrap();
    assert!(matches!(inc.update(&engine,&next,dirty,blur(),FailureSchedule::default()),Err(ColorPipeError::ReuseRejected(_))));
    assert_eq!(bits(inc.output()),before);
}

#[test]
fn failed_update_keeps_previous_frame_and_retry_matches_full_recompute(){
    let engine=engine(BorderMode::Mirror);
    let image=pattern(W,H);
    let mut inc=IncrementalRenderer::new(&engine,&image,blur(),FailureSchedule::default()).unwrap();
    let baseline_crc=inc.receipt().pixel_crc32;
    let before=bits(inc.output());
    let dirty=Rect{x:0,y:0,width:2,height:2};
    let next=repaint(&image,dirty);
    let err=inc.update(&engine,&next,dirty,blur(),FailureSchedule{fail_before_tiles:vec![0]}).unwrap_err();
    assert!(matches!(err,ColorPipeError::InjectedFailure{tile_id:0}));
    assert_eq!(bits(inc.output()),before,"failed update must leave the previous frame readable");
    assert_eq!(inc.receipt().pixel_crc32,baseline_crc);
    let receipt=inc.update(&engine,&next,dirty,blur(),FailureSchedule::default()).unwrap();
    assert_eq!(receipt.committed_tiles,vec![0]);
    let(full,full_receipt)=engine.render_kernel(&next,blur(),FailureSchedule::default()).unwrap();
    assert_eq!(bits(inc.output()),bits(&full),"retry must equal a full recompute of the new input");
    assert_eq!(receipt.pixel_crc32,full_receipt.pixel_crc32);
}

#[test]
fn chained_updates_match_full_recompute(){
    let engine=engine(BorderMode::Transparent);
    let image=pattern(W,H);
    let mut inc=IncrementalRenderer::new(&engine,&image,blur(),FailureSchedule::default()).unwrap();
    let a=Rect{x:0,y:0,width:2,height:2};
    let b=Rect{x:15,y:9,width:3,height:3};
    let next=repaint(&image,a);
    inc.update(&engine,&next,a,blur(),FailureSchedule::default()).unwrap();
    let next2=repaint(&next,b);
    inc.update(&engine,&next2,b,blur(),FailureSchedule::default()).unwrap();
    let(full,_)=engine.render_kernel(&next2,blur(),FailureSchedule::default()).unwrap();
    assert_eq!(bits(inc.output()),bits(&full));
}
