"""Run from the repo root with python check_retrieval_offline.py. No DB or network."""
if __name__ == "__main__":
    import numpy as np, re, ast
    from types import SimpleNamespace as NS
    from pathlib import Path
    source=Path("server.py").read_text(encoding="utf8")
    for node in ast.parse(source).body:
        if isinstance(node,ast.Assign) and ast.unparse(node.targets[0]) in ('_STYLE_CUT','_STYLE_TAIL_CN','_BRAND_PREFIX'):
            exec(ast.get_source_segment(source,node))
        if isinstance(node,ast.FunctionDef) and node.name in ('distinct_hits','extra_hits','jst_identity','link_identity','clean_style_code','calib_retrieve'):
            node.decorator_list=[]
            if node.name=='calib_retrieve':
                node.args.defaults=[]
            exec("from __future__ import annotations\n"+ast.unparse(node))
    assert distinct_hits(-np.arange(30),['X']*26+list('ABCD'),5)==[0,26,27,28,29]
    assert distinct_hits(np.array([.4,.9,.6]),['A','A','B'],5)==[1,2]
    assert jst_identity(dict(style_code='下架A'))==''
    assert jst_identity(dict(style_code='猫人MR12文胸'))=='MR12'
    keys=[dict(source_type='comp',source_key='q')]
    for st in ['ods','jst']:
        for k in 'AABCDE':
            keys.append(dict(source_type=st,source_key=k,item_id=k,style_code=k if st=='jst' else None,img_url='main',shop_name='store'))
    def load_index():
        return dict(keys=keys,vectors=np.array([[1.,0.]]+[[.5,.866]]*12))
    def jst_multi_index():
        return np.array([[.96,.28]]),[('E','alt')]
    enc_img_url=str
    import sys
    sys.modules["patch_match"]=NS(tokens_from_bytes=lambda b:None,fetch_image=lambda u:None)
    sys.modules["jst_pool"]=NS(load_pools=lambda ids,keys:(ids,None))
    result=calib_retrieve(NS(query=NS(source_type='comp',source_key='q')),None)
    assert len(result['own'])==len(result['jst'])==5
    assert result['own'][0]['shop_name']=='store' and not result['own'][0]['style_code']
    assert result['jst'][0]['img_url']=='alt' and result['jst'][0]['score']==.96
    print("passed")
    import textwrap
    M=np.array([[1.,0.]])
    jst_idx=np.arange(7,13)
    jst_ids=[jst_identity(keys[i]) for i in jst_idx]
    penalties=np.zeros(6)
    jst_top_n=5
    for active in [False,True]:
        multi_v,multi_keys=jst_multi_index() if active else (None,None)
        S_jst=np.array([[.7,.6,.5,.4,.3,.2]])
        start=source.index("    jst_part, jst_scores, matched_urls")
        stop=source.index("    k_jst = len(jst_part[0])",start)
        exec(textwrap.dedent(source[start:stop]))
        assert len(jst_part[0])==5
        assert matched_urls[0][0]==('alt' if active else 'main')
        assert jst_ids[jst_part[0][0]]==('E' if active else 'A')
    print('batch passed')
