"""从同一个已存清单前缀独立提问，包含原四问的内存与恢复对照。"""
import argparse
from hashlib import file_digest
import http.client
import json
import os
from pathlib import Path
import runpy
from time import monotonic
from real_cases import ANSWER, BOS, USER, make_case

dialogue=runpy.run_path(str(Path(__file__).with_name("run-dialogue.py")))


def questions(indices):
    for mode in ("number","quote"):
        for i in indices:
            if mode=="number":
                question=f"请单独查出记录{i:04d}的盘点数。只写四位数字。"
            else:
                question=f"请从上面的清单逐字抄出记录{i:04d}的完整一行，从“记录”到句号，不要解释。"
            yield f"{mode}-{i}",question


def main(args):
    if os.getenv("P04_SAVE")!="1":
        raise SystemExit("必须开启槽位保存")
    args.out.mkdir()
    n=int(os.environ["P04_ROWS"])
    task=os.getenv("P04_SCENARIO","lookup")
    if task not in ("lookup","lookup-alt"):
        raise SystemExit(task)
    conn=http.client.HTTPConnection("127.0.0.1",args.port,timeout=args.timeout)
    path=args.out.parent/"slots"/"prefix.bin"
    assert not path.exists()

    post=dialogue["bind_post"](conn)
    meta=dict(task=task,n=n,cases={},actions=[])
    def save():
        (args.out/"branches.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n")

    def action(label,name):
        start=monotonic()
        result=json.load(post("/slots/0?action="+name,dict(filename=path.name)))
        meta["actions"].append(dict(name=name,case=label,seconds=monotonic()-start,result=result))
        save()
        assert result["id_slot"]==0
        return result

    def generate(label,tokens,live):
        record=dialogue["stream"](post,args.out/label,tokens,args.n_predict if live else 1,live)
        meta["cases"][label]=record
        save()
        t=record["timings"]
        print(label,t["cache_n"],t["prompt_n"],t["predicted_n"],round(record["first"],3),
              round(t["predicted_per_second"],3),record["stop"],flush=True)
        assert t["cache_n"]==(len(prefix) if live else 0)

    start=monotonic()
    try:
        original,info,_=make_case(task,n,post)
        opening=info["messages"][0]["content"].rsplit("依次查出记录",1)[0]
        assert opening.endswith("\n\n") and len(original)==n
        planned={"joint":original}
        for label,question in questions(info["indices"]):
            message=opening+question
            body=dict(messages=[dict(role="user",content=message)],add_generation_prompt=True,
                      chat_template_kwargs=info["template_kwargs"],reasoning_effort="none")
            template=json.load(post("/apply-template",body))
            assert template["prompt"]==BOS+USER+message+ANSWER
            planned[label]=template["tokens"]
        length=min(dialogue["common"](original,t) for t in planned.values())
        assert n-128<=length<n and all(len(t)>length for t in planned.values())
        prefix=original[:length]
        meta.update(prefix=length,indices=info["indices"],setup_s=monotonic()-start)
        (args.out/"document.txt").write_text(info["prompt_text"],encoding="utf8")
        # 只消费共同提示，生成的探测 token 不进入任何一个分支。
        generate("prefix",prefix,False)
        saved=action("prefix","save")
        assert saved["n_saved"]==length and saved["n_written"]==path.stat().st_size>0
        with path.open("rb") as f:
            meta["slot_sha256"]=file_digest(f,"sha256").hexdigest()
        save()
        generate("memory",original,True)
        for label,tokens in planned.items():
            assert action(label,"erase")["n_erased"]>=length
            loaded=action(label,"restore")
            assert loaded["n_restored"]==length and loaded["n_read"]==saved["n_written"]
            generate(label,tokens,True)
        meta["elapsed_s"]=monotonic()-start
        save()
    finally:
        conn.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("port",type=int)
    ap.add_argument("out",type=Path)
    ap.add_argument("--n-predict",type=int,required=True)
    ap.add_argument("--timeout",type=int,required=True)
    main(ap.parse_args())
