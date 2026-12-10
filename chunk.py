"""render part P of N as 4 parallel frame-exact chunks: out/c_000.mp4 ..."""
import json,subprocess,sys
P,N=int(sys.argv[1]),int(sys.argv[2]); F=round(json.load(open("timeline.json",encoding="utf8"))["dur"]*24); K=N*4; ps=[]
for c in range(P*4,P*4+4):
    a,b=F*c//K,F*(c+1)//K
    ps.append(subprocess.Popen([sys.executable,"-X","utf8","-u","stage.py",repr(a/24),repr(b/24),f"out/c_{c:03d}.mp4","noaudio"]))
sys.exit(max(p.wait() for p in ps))
