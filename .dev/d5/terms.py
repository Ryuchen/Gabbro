def header(s,name):
    tag=name.split('_')[0]
    start=s.index('  } else if (BITS == 3)',s.index('inline float qdot_n'))
    end=s.index('  } else if (BITS == 4)',start)
    lines=['  } else if (BITS == 3) {']
    if tag.startswith('wide'):
        lines+=['    const device ushort* us = (const device ushort*)w;']
    if tag.startswith('pack'):
        lines+=['    const ushort3 us = ushort3(*(const device packed_ushort3*)w);']
    if tag=='shuf':
        lines+=['    const uint lane = simd_lane_id;', '    const device uint* wb = (const device uint*)(w-6*lane);','    const uint a=wb[lane], b=wb[32+(lane>>1)];',
            '    uint lo=simd_shuffle(a,ushort((3*lane/2)%32)), hi=simd_shuffle(a,ushort((3*lane/2+1)%32));',
            '    lo=lane>=22?simd_shuffle(b,ushort(2*(3*lane/2%32))):lo;',
            '    hi=lane>=21?simd_shuffle(b,ushort(2*((3*lane/2+1)%32))):hi;',
            '    const ushort3 us=ushort3(ushort(lo >> (16*(lane&1))),ushort((lane&1)? hi:(lo>>16)),ushort(hi >> (16*(lane&1))));']
    if tag=='vec':
        lines+=['    const ushort3 u=ushort3(*(const device packed_ushort3*)w);','    const uchar2 aa=as_type<uchar2>(u.x),bb=as_type<uchar2>(u.y),cc=as_type<uchar2>(u.z);','    const uchar2 a=uchar2(aa.x,bb.y),b=uchar2(aa.y,cc.x),c=uchar2(bb.x,cc.y);']
    for i in range(16):
        k=3*i
        left=min(3,8-k%8)
        for pos,n in [(k,left),(k+left,3-left)]:
            if n==0:continue
            val=f'w[{pos//8}]';shift=pos%8
            mul=256 if pos!=k else 1
            if tag.startswith(('wide','pack','shuf')):
                val=f'us[{pos//16}]'
                if tag in ('wide8','pack8'):
                    if (pos//8)%2:val=f'({val}>>8)'
                else:
                    shift=pos%16
                    if shift>=8:mul/=256
            if tag=='vec':
                val='abc'[pos//8%3]
            mask=((1<<n)-1)<<shift
            if tag in ('uchar','vec'):
                expr=f'({val} & uchar({mask}))'
                if tag=='vec':expr+=f'[{i//8}]'
            elif tag in ('pack','wide','shuf','pack8','wide8'):
                expr=f'ushort({val} & ushort({mask}))'
            elif tag=='shift':
                expr=f'(({val}>>{shift}) & {(1<<n)-1})'
                mul*=1<<shift
            else:
                expr=f'({val} & {mask})'
            expr=f'float(half({expr}))' if 'fp16' in name else f'float({expr})'
            if tag=='magic':expr=f'float(as_type<half>(ushort({expr})|ushort(0x6400))-half(1024))'
            scale='' if mul==1 else f' * {float(mul)}f'
            lines.append(f'    accum += {expr} * (x_thread[{i}]{scale});')
    return s[:start]+'\n'.join(lines)+'\n'+s[end:]
