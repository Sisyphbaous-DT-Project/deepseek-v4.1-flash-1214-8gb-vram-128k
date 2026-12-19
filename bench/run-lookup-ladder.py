"""单进程内独立处理短、长、再到短的清单。每次从头预填，禁用提示复用。"""
import argparse
import http.client
import json
from pathlib import Path
import runpy
from real_cases import make_case, score_case

client=runpy.run_path(str(Path(__file__).with_name("run-dialogue.py")))
LENGTHS=(2048,8192,16384,32768,2048)


def main(args):
    args.out.mkdir()
    conn=http.client.HTTPConnection("127.0.0.1",args.port,timeout=args.timeout)
    post=client["bind_post"](conn)
    try:
        for i,n in enumerate(LENGTHS):
            d=args.out/str(i)
            prompt,answer,_=make_case("lookup",n,post)
            result=client["stream"](post,d,prompt,args.n_predict,False)
            (d/"prompt-source.txt").write_text(answer["prompt_text"],encoding="utf8")
            (d/"answers.json").write_text(json.dumps(answer,ensure_ascii=False)+"\n",encoding="utf8")
            score=score_case("lookup",result["text"],answer)
            score.update(token_ids=result["tokens"],actual_size=len(prompt),first_token_s=result["first"],
                         wall_s=result["wall"],engine=result["timings"],stop_type=result["stop"])
            (d/"spec-score.json").write_text(json.dumps(score,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
            print(i,n,score["correct"],score["content_correct"],round(result["first"],3),
                  round(result["timings"]["predicted_per_second"],3),flush=True)
    finally:
        conn.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("port",type=int)
    cli.add_argument("out",type=Path)
    cli.add_argument("--timeout",type=int,required=True)
    cli.add_argument("--n-predict",type=int,required=True)
    main(cli.parse_args())
