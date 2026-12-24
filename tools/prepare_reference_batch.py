"""Prepare sequential ComfyUI API graphs from references or prompt lists; never queue jobs."""
import argparse
from pathlib import Path
import copy
import json
import sys
import tempfile
import os

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PromptAndDirector.preparation import folder_files, MAX_TEXT

def literal_slot(graph,node,field):
    if not isinstance(graph.get(node),dict):
        raise ValueError(f"Missing node {node}")
    value=graph[node].get("inputs",{}).get(field)
    if not isinstance(value,str):
        raise ValueError(f"{node}.{field} must be a literal string")
    return value

def validate_template(template,prompt_node,save_node,prefix,prompt_field):
    if not prefix or not prefix.isascii() or not all(c.isalnum() or c in "-_" for c in prefix):
        raise ValueError("Use an ASCII alphanumeric batch name")
    if not isinstance(template,dict) or not template or "nodes" in template:
        raise ValueError("Use a reviewed ComfyUI API-format export")
    default=literal_slot(template,prompt_node,prompt_field)
    literal_slot(template,save_node,"filename_prefix")
    if (prompt_node,prompt_field)==(save_node,"filename_prefix"):
        raise ValueError("Choose distinct input fields")
    return default

def job(template,index,prefix,prompt_node,prompt_field,save_node,prompt):
    name=f"{prefix}_{index:04d}"
    graph=copy.deepcopy(template)
    graph[prompt_node]["inputs"][prompt_field]=prompt
    graph[save_node]["inputs"]["filename_prefix"]="Porosh/"+name
    return name+".api.json",graph

def jobs(template,input_root,folder,load_node,prompt_node,save_node,prefix,prompt_field="text"):
    default=validate_template(template,prompt_node,save_node,prefix,prompt_field)
    literal_slot(template,load_node,"image")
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
        name,graph=job(template,i,prefix,prompt_node,prompt_field,save_node,prompt)
        graph[load_node]["inputs"]["image"]=p.relative_to(root).as_posix()
        yield name,graph

def prompt_jobs(template,prompts,prompt_node,save_node,prefix,prompt_field="text"):
    validate_template(template,prompt_node,save_node,prefix,prompt_field)
    if not isinstance(prompts,list) or not 1<=len(prompts)<=500:
        raise ValueError("Provide a JSON array of 1–500 prompt strings")
    for i,prompt in enumerate(prompts,1):
        if not isinstance(prompt,str) or not prompt.strip() or len(prompt.encode("utf-8"))>MAX_TEXT:
            raise ValueError(f"Prompt {i} must be nonempty and at most 64 KiB")
        yield job(template,i,prefix,prompt_node,prompt_field,save_node,prompt)

def prepare(template,input_root,folder,load_node,prompt_node,save_node,prefix,output,prompt_field="text"):
    return write_jobs(jobs(template,input_root,folder,load_node,prompt_node,save_node,prefix,prompt_field),output)

def prepare_prompts(template,prompts,prompt_node,save_node,prefix,output,prompt_field="text"):
    return write_jobs(prompt_jobs(template,prompts,prompt_node,save_node,prefix,prompt_field),output)

def write_jobs(entries,output):
    output=Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output folder")
    if not output.parent.is_dir():
        raise ValueError("Output parent must already exist")
    with tempfile.TemporaryDirectory(prefix=".porosh-batch-",dir=output.parent) as d:
        stage=Path(d)/"batch"
        stage.mkdir()
        names=[]
        for name,graph in entries:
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
    p.add_argument("--input-root",type=Path)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--folder")
    mode.add_argument("--prompts",type=Path,help="JSON array of prompt strings")
    p.add_argument("--load-node")
    for name in ("prompt-node","save-node","prefix"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--prompt-field",default="text")
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    if a.template.stat().st_size>4*1024*1024:
        raise ValueError("API template exceeds 4 MiB")
    template=json.loads(a.template.read_text(encoding="utf-8-sig"))
    if a.prompts is not None:
        if a.input_root is not None or a.load_node is not None:
            p.error("--prompts uses the existing template reference, not --input-root or --load-node")
        if a.prompts.stat().st_size>8*1024*1024:
            raise ValueError("Prompt list exceeds 8 MiB")
        prompts=json.loads(a.prompts.read_text(encoding="utf-8-sig"))
        n=prepare_prompts(template,prompts,a.prompt_node,a.save_node,a.prefix,a.output,a.prompt_field)
    else:
        if a.input_root is None or a.load_node is None:
            p.error("--folder requires --input-root and --load-node")
        n=prepare(template,a.input_root,a.folder,a.load_node,a.prompt_node,a.save_node,a.prefix,a.output,a.prompt_field)
    print(f"Prepared {n} API graphs. No images decoded or jobs queued.")

if __name__=="__main__":
    main()
