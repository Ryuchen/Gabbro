from s8 import mx,run,encode,cpu,decode
mx.random.seed(123)
for m,k,n in [(1,2048,1),(3,512,256),(64,2048,128),(4,8192,4)]:
    q,a=encode(mx.random.normal((m,k)))
    w,s=encode(mx.random.normal((n,k)))
    y=run(q,a,w,s,mx.float32)
    ref=decode(q,a,mx.float32)@decode(w,s,mx.float32).T
    c=cpu(q,a,w,s)
    for z in [c,y]:
        err=mx.max(mx.abs(z-ref)).item()
        print(m,k,n,err)
        assert err<0.002
    ix=mx.array([[0,1]]*m)
    v=run(q,a,mx.stack([w,-w]),mx.stack([s,s]),mx.float32,ix,2)
    assert mx.max(mx.abs(v-mx.stack([ref,-ref],axis=1))).item()<0.002
