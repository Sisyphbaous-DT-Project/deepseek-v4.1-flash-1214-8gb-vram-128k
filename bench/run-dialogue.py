"""真实聊天模板的多轮纠错，逐轮自然结束，末轮再以空缓存重放。"""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
from time import monotonic

from real_cases import make_case

TURNS = [
    (None, ["17:40","南门","K728","扭矩扳手"], ["北门","16:20","K702"]),
    ("有个变动，取件时间调整到18:05，地点改为东门。按这两处改动重写完整提醒，继续带上包裹编号和工具。只发一条简短的中文消息。",
     ["18:05","东门","K728","扭矩扳手"], ["北门","南门","16:20","17:40","K702"]),
    ("包裹编号更正为K803，工具换成数字万用表，其余沿用上次调整。用一句自然的中文提醒接班同事，说清时间、地点、编号和工具，不要提旧安排。",
     ["18:05","东门","K803","数字万用表"], ["北门","南门","16:20","17:40","K702","K728","扭矩扳手"]),
]


BOOK_OPENING = ("我第一次主持旧书交换会，六个人彼此不熟，有人不爱当众讲话。周六下午在二楼阅览室，"
                "总共20分钟，每人带一本读完的旧书。给我一个能照着做的流程，标明每段时长，"
                "也想个不让内向的人尴尬的小环节。120字以内。")
BOOK_TURNS = [
    (None, ["书"], []),
    ("时间临时缩短到12分钟，有一位朋友只能在线参加。你会怎么改？保留不必开口的参与方式，"
     "说清线上那个人怎么选书。用一小段话告诉我，100字以内。", ["书"], []),
    ("好，最后帮我写一条发群里的邀请，周六19:20开始，地点沿用最初的。"
     "写上缩短后的时长、每人要带什么和线上参与方式。只给邀请正文，80字以内。",
     ["周六","19:20","二楼阅览室","书"], ["20分钟","二十分钟","下午"]),
]


def grade_book(i,answer):
    # 自动检查明确约束，环节是否可行与表述是否自然另行阅读原文。
    _,need,old=BOOK_TURNS[i]
    normalized=re.sub(r"\s+","",answer.replace("：",":"))
    missing=[s for s in need if s not in normalized]
    stale=[s for s in old if s in normalized]
    if i==0:
        if not re.search(r"分钟|分[钟）)]|min",normalized):
            missing.append("时长")
    else:
        if not re.search(r"线上|在线|远程|视频|群里|连线|群内|直播|云端|群聊",normalized):
            missing.append("远程方式")
    if i==2:
        if not re.search(r"(?:12|十二)分",normalized):
            missing.append("12分钟")
        if not re.search(r"一本|1本",normalized):
            missing.append("一本")
    limit=(120,100,80)[i]
    return dict(correct=not missing and not stale,format_ok=0<len(normalized)<=limit,
                count=len(normalized),missing=missing,stale=stale)


def grade(i,answer):
    _,need,old=TURNS[i]
    normalized=re.sub(r"\s+","",answer.replace("：",":"))
    missing=[s for s in need if s not in normalized]
    stale=[s for s in old if s in normalized]
    fmt=0<len(re.findall(r"[。！？]+",normalized))<=(2 if i==0 else 1)
    return dict(correct=not missing and not stale,format_ok=fmt,missing=missing,stale=stale)


def common(x,y):
    return next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))


def stream(post,folder,ids,n,cache):
    folder.mkdir()
    body=dict(prompt=ids,n_predict=n,temperature=0,return_tokens=True,stream=True,
              cache_prompt=cache,seed=1234,n_probs=int(os.getenv("P04_PROBS","0")))
    (folder/"request.json").write_text(json.dumps(body)+"\n")
    start=monotonic()
    with post("/completion",body) as res, (folder/"response.sse").open("wb") as raw:
        assert "text/event-stream" in res.getheader("Content-Type","")
        first=None
        final=None
        tokens=[]
        chunks=[]
        for line in res:
            raw.write(line)
            if not line.startswith(b"data:") or line[5:].strip() in [b"",b"[DONE]"]:
                continue
            part=json.loads(line[5:])
            assert final is None
            if part.get("stop"):
                final=part
                continue
            tokens.extend(part.get("tokens",[]))
            chunks.append(part.get("content",""))
            if first is None and (tokens or chunks[-1]):
                first=monotonic()-start
    wall=monotonic()-start
    assert final and not final.get("truncated") and final.get("id_slot")==0
    (folder/"completion.json").write_text(json.dumps(final,ensure_ascii=False)+"\n")
    t=final["timings"]
    assert t["prompt_n"]+t["cache_n"]==len(ids) and t["predicted_n"]==len(tokens) and first is not None
    assert cache or t["cache_n"]==0
    return dict(tokens=tokens,text="".join(chunks),timings=t,stop=final["stop_type"],first=first,wall=wall)


def bind_post(conn):
    def post(path,body):
        # slot 由服务保留。每次独立连入，流结束后不假定 HTTP 连接仍可复用。
        conn.close()
        conn.request("POST",path,json.dumps(body,ensure_ascii=False).encode(),
                     {"Content-Type":"application/json","Connection":"close"})
        res=conn.getresponse()
        if res.status!=200:
            raise RuntimeError(path,res.status,res.read()[:300])
        return res
    return post


def main(args):
    args.out.mkdir()
    conn=http.client.HTTPConnection("127.0.0.1",args.port,timeout=args.timeout)
    post=bind_post(conn)

    scenario=os.getenv("P04_SCENARIO","note")
    if scenario not in ("note","book"):
        raise ValueError(scenario)
    book=scenario=="book"
    turns=BOOK_TURNS if book else TURNS
    grader=grade_book if book else grade
    (args.out/"scenario.txt").write_text(scenario+"\n")
    transcript=[]
    prev=[]
    def evaluate(i,ids,label,warm):
        folder=args.out/label
        result=stream(post,folder,ids,args.n_predict,warm)
        (folder/"messages.json").write_text(json.dumps(messages,ensure_ascii=False,indent=2)+"\n")
        prefix=common(prev,ids) if warm else 0
        result.update(grader(i,result["text"]),label=label,lcp=prefix)
        assert result["timings"]["cache_n"]<=prefix
        transcript.append(result)
        (args.out/"dialogue.json").write_text(json.dumps(transcript,ensure_ascii=False,indent=2)+"\n")
        print(label,len(ids),result["timings"]["cache_n"],prefix,result["stop"],result["correct"],
              result["format_ok"],round(result["first"],3),round(result["timings"]["predicted_per_second"],3),flush=True)
        return result

    try:
        if book:
            first=None
            record=dict(messages=[dict(role="user",content=BOOK_OPENING)],
                        template_kwargs=dict(thinking_mode="chat",enable_thinking=False))
        else:
            first,record,_=make_case("note",2048,post)
        messages=record["messages"]
        for i,(question,_,_) in enumerate(turns):
            if question:
                messages.append(dict(role="user",content=question))
            body=dict(messages=messages,add_generation_prompt=True,reasoning_effort="none",
                      chat_template_kwargs=record["template_kwargs"])
            render=json.load(post("/apply-template",body))
            ids=render["tokens"]
            assert ids[:2]==[0,128803] and ids[-2:]==[128804,128822]
            assert i>0 or book or ids==first
            result=evaluate(i,ids,"turn"+str(i+1),i>0)
            if result["stop"]!="eos":
                raise RuntimeError("dialogue turn unfinished",i+1,result["stop"])
            prev=ids+result["tokens"]
            if i+1<len(turns):
                messages.append(dict(role="assistant",content=result["text"]))
        cold=evaluate(len(turns)-1,ids,"cold",False)
        print("final_same_ids",cold["tokens"]==result["tokens"],flush=True)
    finally:
        conn.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("port",type=int)
    p.add_argument("out",type=Path)
    p.add_argument("--timeout",type=int,required=True)
    p.add_argument("--n-predict",type=int,required=True)
    main(p.parse_args())
