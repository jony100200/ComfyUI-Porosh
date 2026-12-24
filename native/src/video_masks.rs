//! Fused binary H3 mask reduction. Compact cell maps, exact pixel counts,
//! no full-frame expanded masks or Python loop. Input buffers are immutable u8 0/1.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

type Group = (usize,usize);
type Counts = [u64;6];

fn reduce(redraw:&[u8], protect:&[u8], frames:usize,h:usize,w:usize,
          groups:&[Group],protect_wins:bool)->Result<(Vec<u8>,Vec<u8>,Counts),String>{
    let plane=h.checked_mul(w).ok_or("dimension overflow")?;
    let n=plane.checked_mul(frames).ok_or("dimension overflow")?;
    if frames==0 || h==0 || w==0 || h%32!=0 || w%32!=0 || n>512*1024*1024 ||
       redraw.len()!=n || protect.len()!=n {return Err("invalid mask geometry or length".into());}
    if groups.is_empty() || groups[0].0!=0 || groups.last().unwrap().1!=frames ||
       groups.iter().any(|&(a,b)|a>=b || b>frames) ||
       groups.windows(2).any(|x|x[0].1!=x[1].0) {return Err("groups must partition frames".into());}
    let cw=w/32;let ch=h/32;
    let parts:Result<Vec<_>,String>=groups.par_iter().map(|&(start,end)|{
        let mut final_map=vec![0u8;cw*ch];let mut conflicts=vec![0u8;cw*ch];
        let mut stats=[0u64;6];
        for y in 0..ch {for x in 0..cw {
            let mut r=0u64;let mut p=0u64;let mut bad=0u8;
            for f in start..end {for row in y*32..(y+1)*32 {
                let offset=f*plane+row*w+x*32;
                let mut rr=0u32;let mut pp=0u32;
                for (&a,&b) in redraw[offset..offset+32].iter().zip(&protect[offset..offset+32]){
                    bad|=a|b;
                    rr+=a as u32;pp+=b as u32;
                }
                r+=rr as u64;p+=pp as u64;
            }}
            if bad>1{return Err("masks must contain only binary u8 values".into());}
            let has_r=r>0;let has_p=p>0;let both=has_r&&has_p;
            let repaint=has_r&&(!protect_wins||!has_p);
            let i=y*cw+x;final_map[i]=repaint as u8;conflicts[i]=both as u8;
            stats[0]+=has_r as u64;stats[1]+=has_p as u64;stats[2]+=both as u64;stats[3]+=repaint as u64;
            if !repaint{stats[4]+=r;}else{stats[5]+=p;}
        }}
        Ok((final_map,conflicts,stats))
    }).collect();
    let mut maps=Vec::with_capacity(groups.len()*cw*ch);
    let mut conflicts=Vec::with_capacity(groups.len()*cw*ch);let mut stats=[0;6];
    for (m,c,s) in parts? {maps.extend(m);conflicts.extend(c);for i in 0..6{stats[i]+=s[i];}}
    Ok((maps,conflicts,stats))
}

#[pyfunction]
#[pyo3(signature=(redraw,protect,frames,height,width,groups,protect_wins=false))]
#[allow(clippy::too_many_arguments)]
pub fn h3_mask_reduce(py:Python<'_>,redraw:&[u8],protect:&[u8],frames:usize,height:usize,width:usize,groups:Vec<Group>,protect_wins:bool)
->PyResult<(Py<PyBytes>,Py<PyBytes>,Vec<u64>)>{
    let (m,c,s)=py.allow_threads(||reduce(redraw,protect,frames,height,width,&groups,protect_wins)).map_err(PyValueError::new_err)?;
    Ok((PyBytes::new(py,&m).unbind(),PyBytes::new(py,&c).unbind(),s.to_vec()))
}

#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn conflict_and_counts(){
  let mut r=vec![0;2*32*64];let mut p=r.clone();r[0]=1;r[32]=1;p[1]=1;
  let (a,c,s)=reduce(&r,&p,2,32,64,&[(0,2)],true).unwrap();
  assert_eq!(a,vec![0,1]);assert_eq!(c,vec![1,0]);assert_eq!(s,[2,1,1,1,1,0]);
  let (a,_,s)=reduce(&r,&p,2,32,64,&[(0,2)],false).unwrap();
  assert_eq!(a,vec![1,1]);assert_eq!(s,[2,1,1,2,0,1]);
 }
 #[test]fn invalid(){
  let a=vec![0;1024];assert!(reduce(&a,&a,1,32,32,&[(0,0)],false).is_err());
  assert!(reduce(&[2;1024],&a,1,32,32,&[(0,1)],false).is_err());
 }
}
