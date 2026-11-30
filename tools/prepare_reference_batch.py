"""Prepare one native ComfyUI API graph per reference, without loading images or queuing jobs."""
import argparse
from pathlib import Path
import copy
import json
import sys
import tempfile
import os

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from preparation import folder_files, MAX_TEXT

def literal_slot(graph,node,field):
    if not isinstance(graph.get(node),dict):
        raise ValueError(f"Missing node {node}")
    value=graph[node].get("inputs",{}).get(field)
    if not isinstance(value,str):
        raise ValueError(f"{node}.{field} must be a literal string")
    return value

def jobs(template,input_root,folder,load_node,prompt_node,save_node,prefix,prompt_field="text"):
    if not prefix or not prefix.isascii() or not all(c.isalnum() or c in "-_" for c in prefix):
        raise ValueError("Use an ASCII alphanumeric batch name")
    if not isinstance(template,dict) or not template or "nodes" in template:
        raise ValueError("Use a reviewed ComfyUI API-format export")
    literal_slot(template,load_node,"image")
    default=literal_slot(template,prompt_node,prompt_field)
    literal_slot(template,save_node,"filename_prefix")
    if template[load_node].get("class_type")!="LoadImage":
        raise ValueError("Select a native LoadImage node")
    if (load_node,"image")==(prompt_node,prompt_field) or (save_node,"filename_prefix")==(prompt_node,prompt_field) or load_node==save_node:
        raise ValueError("Choose distinct input fields")
    root=Path(input_root).resolve(strict=True)
    files=folder_files(root,folder)
    if not 1<=len(files)<=500:
        raise ValueError("Select a folder of 1–500 references")
    for i,p in enumerate(files,1):
        side=p.with_suffix(".txt")
        prompt=default
        if side.exists():
            if not side.resolve(strict=True).is_relative_to(root):
                raise ValueError("Sidecar escaped input root")
            with side.open("rb") as f:
                data=f.read(MAX_TEXT+1)
            if len(data)>MAX_TEXT:
                raise ValueError("Prompt sidecar exceeds 64 KiB")
            prompt=data.decode("utf-8-sig")
        name=f"{prefix}_{i:04d}"
        graph=copy.deepcopy(template)
        graph[load_node]["inputs"]["image"]=p.relative_to(root).as_posix()
        graph[prompt_node]["inputs"][prompt_field]=prompt
        graph[save_node]["inputs"]["filename_prefix"]="Porosh/"+name
        yield name+".api.json",graph

def prepare(template,input_root,folder,load_node,prompt_node,save_node,prefix,output,prompt_field="text"):
    output=Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output folder")
    if not output.parent.is_dir():
        raise ValueError("Output parent must already exist")
    with tempfile.TemporaryDirectory(prefix=".porosh-batch-",dir=output.parent) as d:
        stage=Path(d)/"batch"
        stage.mkdir()
        names=[]
        for name,graph in jobs(template,input_root,folder,load_node,prompt_node,save_node,prefix,prompt_field):
            (stage/name).write_text(json.dumps(graph,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
            names.append(name)
        (stage/"manifest.json").write_text(json.dumps({"jobs":names},indent=2),encoding="utf-8")
        # Reserve the destination exclusively. Only our newly created directory is populated.
        output.mkdir(exist_ok=False)
        try:
            for p in stage.iterdir():
                os.rename(p,output/p.name)
        except Exception:
            # Preserve partial output for inspection; never delete an existing user's files.
            raise RuntimeError("Batch export interrupted; inspect the newly created output directory")
    return len(names)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--template",required=True,type=Path)
    p.add_argument("--input-root",required=True,type=Path)
    p.add_argument("--folder",required=True)
    for name in ("load-node","prompt-node","save-node","prefix"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--prompt-field",default="text")
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    if a.template.stat().st_size>4*1024*1024:
        raise ValueError("API template exceeds 4 MiB")
    template=json.loads(a.template.read_text(encoding="utf-8-sig"))
    n=prepare(template,a.input_root,a.folder,a.load_node,a.prompt_node,a.save_node,a.prefix,a.output,a.prompt_field)
    print(f"Prepared {n} API graphs. No images decoded or jobs queued.")

if __name__=="__main__":
    main()
