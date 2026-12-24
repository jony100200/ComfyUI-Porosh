//! Loopback transport for the released Rupokar job host; no GPU allocation.
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyBytes};
use std::{io::{BufRead, BufReader, Read, Write}, net::{SocketAddr,TcpStream}, time::Duration};
const MAX_BODY: usize = 64 * 1024 * 1024;
const MAX_HEADER: usize = 16 * 1024;
fn request(port:u16, method:&str, path:&str, body:&[u8], timeout_ms:u64)->Result<(u16,Vec<u8>),String>{
    let fixed=matches!(path,"/rupokar/v1/status"|"/rupokar/v1/catalog"|"/rupokar/v1/jobs");
    let job=path.strip_prefix("/rupokar/v1/jobs/").map(|tail|{
        let id=tail.strip_suffix("/cancel").unwrap_or(tail);
        !id.is_empty() && id.len()<=128 && id.bytes().all(|b|b.is_ascii_alphanumeric()||b==b'-'||b==b'_')
    }).unwrap_or(false);
    if port==0 || !(100..=120000).contains(&timeout_ms) || !matches!(method,"GET"|"POST") || !(fixed||job) || body.len()>MAX_BODY || (method=="GET"&&!body.is_empty()){return Err("Invalid loopback request".into());}
    let addr=SocketAddr::from(([127,0,0,1],port));
    let timeout=Duration::from_millis(timeout_ms);
    let mut s=TcpStream::connect_timeout(&addr,timeout).map_err(|e|e.to_string())?;
    s.set_read_timeout(Some(timeout)).map_err(|e|e.to_string())?;
    s.set_write_timeout(Some(timeout)).map_err(|e|e.to_string())?;
    write!(s,"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",body.len()).map_err(|e|e.to_string())?;
    s.write_all(body).map_err(|e|e.to_string())?;
    let mut reader=BufReader::new(s);
    let mut header=Vec::with_capacity(256);
    while !header.ends_with(b"\r\n\r\n"){
        let rem=MAX_HEADER.saturating_sub(header.len());
        if rem==0{return Err("HTTP header exceeds limit".into());}
        let n=(&mut reader).take(rem as u64).read_until(b'\n',&mut header).map_err(|e|e.to_string())?;
        if n==0{return Err("Unexpected EOF while reading HTTP header".into());}
    }
    let head=std::str::from_utf8(&header).map_err(|e|e.to_string())?;
    let mut lines=head.lines();
    let mut status_line=lines.next().ok_or("Missing status line")?.split_whitespace();
    if !matches!(status_line.next(),Some("HTTP/1.1"|"HTTP/1.0")){return Err("Unexpected HTTP protocol".into());}
    let code:u16=status_line.next().ok_or("Missing status")?.parse::<u16>().map_err(|e|e.to_string())?;
    let mut length=None;
    for line in lines{
        if let Some((k,v))=line.split_once(':'){
            if k.eq_ignore_ascii_case("transfer-encoding"){return Err("Unsupported transfer encoding".into());}
            if k.eq_ignore_ascii_case("content-length"){
                if length.is_some(){return Err("Duplicate Content-Length".into());}
                length=Some(v.trim().parse::<usize>().map_err(|e|e.to_string())?);
            }
        }
    }
    let n=length.ok_or("Missing Content-Length")?;
    if n>MAX_BODY{return Err("HTTP body exceeds 64 MiB bridge limit".into());}
    let mut response=vec![0;n];reader.read_exact(&mut response).map_err(|e|e.to_string())?;
    Ok((code,response))
}
#[pyfunction]
pub fn rupokar_http(py:Python<'_>,port:u16,method:String,path:String,body:Vec<u8>,timeout_ms:u64)->PyResult<(u16,Py<PyBytes>)>{
    let (code,data)=py.allow_threads(move||request(port,&method,&path,&body,timeout_ms)).map_err(PyRuntimeError::new_err)?;
    Ok((code,PyBytes::new(py,&data).unbind()))
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn blocks_invalid_path(){assert!(request(1234,"GET","/other",b"",100).is_err());}
    #[test]fn reads_exact_length(){
        let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();let port=listener.local_addr().unwrap().port();
        let t=std::thread::spawn(move||{let(mut s,_)=listener.accept().unwrap();let mut reader=BufReader::new(&mut s);let mut line=String::new();loop{line.clear();reader.read_line(&mut line).unwrap();if line=="\r\n"||line.is_empty(){break;}}drop(reader);s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}").unwrap();});
        assert_eq!(request(port,"GET","/rupokar/v1/status",b"",1000).unwrap(),(200,b"{}".to_vec()));t.join().unwrap();
    }
}
