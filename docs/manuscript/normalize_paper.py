from pathlib import Path
p=Path(r'C:\Users\lbwnb\Documents\Codex\2026-12-01\zi\outputs\manuscript\论文初稿_中文.md')
lines=p.read_text(encoding='utf-8-sig').splitlines()
repls={
1:'**边际频次独立背景：Eᵢⱼ(ind) = nᵢ nⱼ / N**',
2:'**记录 r 含元素 i 的概率：pᵣᵢ = xₖᵣ yᵢ / (1 + xₖᵣ yᵢ)**',
3:'**块内配对修正：ωᵣ = kᵣ(kᵣ − 1) / [kᵣ² − Σᵢ pᵣᵢ²]；Eᵢⱼ(BiCM) = Σᵣ ωᵣ pᵣᵢ pᵣⱼ**',
4:'**跨金属与非金属块的期望：Eᵢⱼ(BiCM) = Σᵣ pᵣᵢ(M) pᵣⱼ(X)**',
5:'**Cᵢⱼ | λᵢⱼ ~ Poisson(Eᵢⱼ λᵢⱼ)；λᵢⱼ ~ Gamma(a, b)，b 为 rate 参数**',
6:'**λᵢⱼ | Cᵢⱼ, Eᵢⱼ ~ Gamma(a + Cᵢⱼ, b + Eᵢⱼ)**',
8:'**log EBGMᵢⱼ = E[log λᵢⱼ | Cᵢⱼ,Eᵢⱼ] = ψ(a+Cᵢⱼ) − log(b+Eᵢⱼ)**',
9:'**候选分数：Sg = (1/10) Σ(i,j ∈ g) log EBGMᵢⱼ**'
}
out=[]; i=0; block=0
while i<len(lines):
    line=lines[i].strip()
    if line in (r'\[',r'\\['):
        block+=1; j=i+1; expr=[]
        while j<len(lines) and lines[j].strip() not in (r'\]',r'\\]'):
            if lines[j].strip(): expr.append(lines[j].strip())
            j+=1
        if block==7:
            txt='**分量 k 的负二项边际似然：Lₖ(C,E) = Γ(aₖ+C)/[Γ(aₖ) C!] · [bₖ/(bₖ+E)]ᵃᵏ · [E/(bₖ+E)]ᶜ**'
        else: txt=repls[block]
        out.extend(['',txt,''])
        i=j+1; continue
    out.append(lines[i]); i+=1
s='\n'.join(out)+'\n'
# replace old image-only ranking figure with a concrete four-task table
old='![图3 候选排序展示](figures/fig3e_rankings_logEBGM.png)\n\n**图3.** 不同候选任务下的高排名组合示例。候选排序用于提出后续核查线索，不表示材料性能推荐。'
new='''**表 3　主方法（BiCM + 单 Gamma + EBGM）下各候选任务的榜首组合（参考上限 150）。**

| 任务 | 候选数 | 榜首组合 | 平均 log EBGM | 最弱边 | 最弱边 log EBGM |
|---|---:|---|---:|---|---:|
| 五元金属 | 15,504 | Pt–Pd–Rh–Au–Ag | 0.547 | Rh–Ag | −0.039 |
| 四金属 + 一非金属 | 33,915 | Pt–Pd–Au–Ag + Te | 0.422 | Au–Te | −0.172 |
| 四种非贵金属 + 一种贵金属 | 5,005 | Ni–Fe–Pt–Mn–Cr | 0.234 | Pt–Mn | −0.251 |
| 四种非贵金属 + Pt | 715 | Ni–Fe–Pt–Mn–Cr | 0.234 | Pt–Mn | −0.251 |

这张表只描述各自候选空间内的排序结果。两个含 Pt 任务因候选集合不同而出现相同榜首；得分不表示实验活性或合成可行性。'''
if old in s: s=s.replace(old,new)
else: print('image section absent')
s=s.replace('表 2 报告 DOI 整簇五折交叉验证结果。主方法在四类候选的 T₂ 相关均值','**表 2　DOI 整簇五折交叉验证结果（均值 ± 标准差）。**\n\nDOI 整簇五折交叉验证结果显示，主方法在四类候选的 T₂ 相关均值')
s=s.replace('4N+1N 任务','“四种非贵金属 + 一种贵金属”任务')
s=s.replace('4N+1N |','四种非贵金属 + 一种贵金属 |')
s=s.replace('4N+Pt','四种非贵金属 + Pt')
p.write_text(s,encoding='utf-8')
print('equation blocks normalized:',block,'file length:',len(s))
