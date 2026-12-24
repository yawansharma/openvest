"""Write refs.bib from arXiv's own records (data/arxiv.xml), so titles and authors are not typed by hand."""
import xml.etree.ElementTree as E, re
n={'a':'http://www.w3.org/2005/Atom'}
K={'2410.02073':('depthpro','ICLR',2025),'2611.26603':('depthpro2',0,2026),'2508.10104':('dinov3',0,2025),'2304.07193':('dinov2','Transactions on Machine Learning Research',2024),'2103.13413':('dpt','ICCV',2021),'2010.11929':('vit','ICLR',2021),'2309.16588':('registers','ICLR',2024),'2506.08010':('testregisters',0,2025),'2510.04547':('regcache','ICML',2026),'2402.17762':('massive','COLM',2024),'2211.10438':('smoothquant','ICML',2023),'2210.17323':('gptq','ICLR',2023),'2306.00978':('awq','MLSys',2024),'2404.00456':('quarot','NeurIPS',2024),'2405.16406':('spinquant','ICLR',2025),'2307.13304':('quip','NeurIPS',2023),'2402.04396':('quipsharp','ICML',2024),'1902.08153':('lsq','ICLR',2020),'1712.05877':('jacob','CVPR',2018),'1308.3432':('ste',0,2013),'2106.08295':('whitepaper',0,2021),'2004.10568':('adaround','ICML',2020),'2102.05426':('brecq','ICLR',2021),'1906.04721':('dfq','ICCV',2019),'2111.12293':('ptq4vit','ECCV',2022),'2212.08254':('repqvit','ICCV',2023),'2111.13824':('fqvit','IJCAI',2022),'2211.16056':('noisyquant','CVPR',2023),'2101.01321':('ibert','ICML',2021),'2004.07320':('quantnoise','ICLR',2021),'2209.13325':('outliersup','NeurIPS',2022),'2503.16709':('quartdepth','CVPR',2025),'2406.09414':('dav2','NeurIPS',2024),'1907.01341':('midas','IEEE Transactions on Pattern Analysis and Machine Intelligence',2022),'2302.12288':('zoedepth',0,2023),'2307.10984':('metric3d','ICCV',2023),'2109.07547':('raftstereo','3DV',2021),'2104.09864':('rope',0,2021),'2012.12877':('deit','ICML',2021),'2103.17239':('cait','ICCV',2021),'1405.0312':('coco','ECCV',2014),'1503.02531':('distill',0,2015),'2305.17888':('llmqat',0,2023),'1606.08415':('gelu',0,2016),'1607.06450':('layernorm',0,2016),'1711.05101':('adamw','ICLR',2019),'2612.09186':('bitflips',0,2026),'2412.05594':('hailolidar',0,2024),'2503.02891':('vitedge',0,2025),'2602.06300':('bpu',0,2026),'2208.07339':('llmint8','NeurIPS',2022),'1706.03762':('attention','NeurIPS',2017),'1610.02055':('places',0,2016)}
L={'ICLR':'International Conference on Learning Representations (ICLR)','ICML':'International Conference on Machine Learning (ICML)','NeurIPS':'Advances in Neural Information Processing Systems (NeurIPS)','CVPR':'IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)','ICCV':'IEEE/CVF International Conference on Computer Vision (ICCV)','ECCV':'European Conference on Computer Vision (ECCV)','IJCAI':'International Joint Conference on Artificial Intelligence (IJCAI)','MLSys':'Conference on Machine Learning and Systems (MLSys)','COLM':'Conference on Language Modeling (COLM)','3DV':'International Conference on 3D Vision (3DV)'}
o=[]
for e in E.parse('data/arxiv.xml').getroot().findall('a:entry',n):
    i=re.sub(r'v\d+$','',e.findtext('a:id',namespaces=n).split('/')[-1]); k,v,y=K.pop(i); t=' '.join(e.findtext('a:title',namespaces=n).split()).replace('&','\\&').replace('#','\\#')
    au=[x.findtext('a:name',namespaces=n) for x in e.findall('a:author',n)]; au=au if len(au)<=10 else au[:8]+['others']
    f=f"  title = {{{{{t}}}}},\n  author = {{{' and '.join(au)}}},\n  year = {{{y}}},\n  "
    if v in L: o.append(f"@inproceedings{{{k},\n{f}booktitle = {{{L[v]}}},\n  note = {{arXiv:{i}}}\n}}")
    elif v: o.append(f"@article{{{k},\n{f}journal = {{{v}}},\n  note = {{arXiv:{i}}}\n}}")
    else: o.append(f"@article{{{k},\n{f}journal = {{arXiv preprint arXiv:{i}}}\n}}")
assert not K,K
o.append(r"""@article{kunsch,
  title = {{The Jackknife and the Bootstrap for General Stationary Observations}},
  author = {Hans R. K{\"u}nsch}, journal = {The Annals of Statistics}, volume = {17}, number = {3}, pages = {1217--1241}, year = {1989}
}
@article{eta,
  title = {{Wearable Obstacle Avoidance Electronic Travel Aids for Blind: A Survey}},
  author = {Dimitrios Dakopoulos and Nikolaos G. Bourbakis}, journal = {IEEE Transactions on Systems, Man, and Cybernetics, Part C}, volume = {40}, number = {1}, pages = {25--35}, year = {2010}
}
@manual{dfc,
  title = {{Hailo Dataflow Compiler User Guide, release 3.34}}, author = {{Hailo Technologies}}, year = {2026}, note = {Vendor documentation, developer zone}
}
@misc{modelzoo,
  title = {{Hailo Model Zoo}}, author = {{Hailo Technologies}}, year = {2026}, howpublished = {\url{https://github.com/hailo-ai/hailo_model_zoo}}
}""")
open('refs.bib','w').write('\n\n'.join(o)+'\n'); print(len(o))
