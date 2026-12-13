import json
import mlx.core as mx
import mlx.nn as nn
from common20 import out
from omlx.patches import qwen35_gdn_prework as pre
from omlx.patches import qwen35_gdn_verify_fused as replay

def sweep():
    x=mx.arange(65536,dtype=mx.uint32).astype(mx.uint16).view(mx.bfloat16)
    x=mx.concatenate([x[:0x7f80],x[0x8000:0xff80]])
    ref=nn.softplus(x)
    g=mx.exp(-ref.astype(mx.float32))
    data={}
    for mode in ('stock','log','loge','exp'):
        h=pre._QWEN4_DECODE_HEADER
        if mode in ('log','loge'):
            h=h.replace('metal::log(xp1)','metal::precise::log(xp1)')
        if mode in ('exp','loge'):
            h=h.replace('metal::precise::exp(float(neg_abs))','metal::exp(float(neg_abs))')
        k=mx.fast.metal_kernel(name='bf_round_'+mode,input_names=['x'],output_names=['sp','y'],header=h+replay._decay_header(),source="""
        const uint i=thread_position_in_grid.x;
        sp[i]=omlx_softplus(x[i]);
        y[i]=gdn_decay(x[i],bfloat16_t(0),-1.f);
        """)
        a,b=k(inputs=[x],grid=(x.size,1,1),threadgroup=(128,1,1),output_shapes=[x.shape]*2,output_dtypes=[mx.bfloat16,mx.float32])
        for kind,actual,want in [('softplus',a,ref),('replay',b,g)]:
            j=mx.argmax(mx.abs(actual.astype(mx.float32)-want.astype(mx.float32))).item()
            data[mode+kind]=[x.size,mx.sum(actual!=want).item(),x[j].item(),actual[j].item(),want[j].item()]
            print(mode,kind,data[mode+kind])
    (out/'bf.json').write_text(json.dumps(data))
if __name__=='__main__':sweep()
