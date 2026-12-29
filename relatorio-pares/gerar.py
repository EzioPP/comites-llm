"""Recria as figuras vetoriais, o fonte LaTeX e a prévia em PDF com Matplotlib."""
import csv,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'Liberation Sans'})
W,H=595,842
ink='122C40'; teal='006E69'; pale='E7F4F0'; light='F1F5F7'; muted='486075'; line='CBD9E0'; gold='B45223'; white='FFFFFF'
def read(n):
    with open('dados/'+n+'.csv') as f:return list(csv.DictReader(f))
pairs=sorted(read('duplas_acertos_por_rodada'),key=lambda r:-int(r['r3']))
models=['qwen4','gemma','llama','gpt-6-luna','claude-haiku-5-5']
short=dict(zip(models,['Qwen4','Gemma','Llama','Luna','Haiku']))
cs={(r['group'],r['contrast']):r for r in read('duplas_contrastes_ic95')}
def fmt(x,n=1):return f'{x:.{n}f}'.replace('.',',')
def sign(x,n=1):return ('+' if x>0 else '')+fmt(x,n)
def label(k):return ' + '.join(short[m] for m in k.split('+'))
def hom(r):return len(set(r['pair'].split('+')))==1
def mean(k,h):
    v=[int(r[k]) for r in pairs if hom(r)==h]
    return 100*sum(v)/(250*len(v))
def font(s,f):
    return FontProperties(family='Liberation Serif' if f in 'ST' else 'Liberation Sans',size=s,weight='bold' if f in 'BT' else 'normal')
def width(t,s,f):return TextToPath().get_text_width_height_descent(t,font(s,f),ismath=False)[0]
def canvas(w,h):
    fig=plt.figure(figsize=(w/72,h/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
    ax.axis('off')
    return fig,ax
def text(a,x,y,t,s=10,c=ink,f='R',align='left'):
    a.text(x,y,t,fontproperties=font(s,f),ha=align,va='baseline',color='#'+c,parse_math=False)
def box(a,x,y,w,h,c):a.add_patch(Rectangle((x,y),w,h,fc='#'+c,ec='none'))
def seg(a,x,y,X,Y,c=line,l=.6,d='-'):a.plot([x,X],[y,Y],color='#'+c,lw=l,ls=d,solid_capstyle='round')
def mark(a,x,y,c,m='o',s=6):a.plot(x,y,marker=m,ms=s,mfc='#'+c,mec='white',mew=.65)
def trajectory(a):
    for v in range(68,85,4):
        y=190-(v-68)*9
        seg(a,32,y,406,y)
        text(a,25,y+3,str(v)+'%',9,muted,align='right')
    xs=[57,161,264,366]
    for x,k in zip(xs,['R0  Inicial','R1','R2','R3']):
        text(a,x,211,k,10,ink,'B','center')
    for h,col,m in [(False,teal,'o'),(True,gold,'s')]:
        ys=[mean('r'+str(i),h) for i in range(4)]
        yp=[190-(v-68)*9 for v in ys]
        for j in range(3):seg(a,xs[j],yp[j],xs[j+1],yp[j+1],col,2.2,'--' if h else '-')
        for j,(x,y) in enumerate(zip(xs,yp)):
            mark(a,x,y,col,m,7)
            text(a,x,y+(17 if h else -10),fmt(ys[j],2),10,col,'B','center')
        text(a,415,yp[-1]+3,'Homogêneas' if h else 'Heterogêneas',10,col,'B')
    text(a,0,14,'Acurácia média das duplas (%)',10,ink,'B')
    text(a,505,14,'250 questões por dupla',9,muted,'R','right')
def ranking(a):
    xs=[150,198,244,290,336]
    for x,k in zip(xs,['R0','Solo','R1','R2','R3']):text(a,x,15,k,9,muted,'B','right')
    text(a,2,15,'Dupla',9,muted,'B')
    text(a,505,15,'R3 − R0  (pp)',9,muted,'B','right')
    seg(a,0,23,505,23,ink,1)
    for i,r in enumerate(pairs):
        y=40+i*23
        if i==0:box(a,0,y-15,505,23,pale)
        elif i%2==0:box(a,0,y-15,505,23,light)
        col=gold if hom(r) else teal
        mark(a,6,y-3,col,'s' if hom(r) else 'o',6)
        text(a,16,y,label(r['pair']),9.8,ink,'B' if not i else 'R')
        for x,k in zip(xs,['r0','solo','r1','r2','r3']):
            text(a,x,y,fmt(int(r[k])*.4),10,ink,'B' if k=='r3' else 'R','right')
        diff=(int(r['r3'])-int(r['r0']))*.4
        box(a,378+min(0,diff*4.35),y-9,abs(diff)*4.35,10,col)
        text(a,504,y,sign(diff),10,col,'B','right')
    seg(a,378,25,378,370,muted,.65)
    seg(a,0,370,505,370,ink)
    for x,c,m,n in [(5,teal,'o','Modelos diferentes'),(126,gold,'s','Mesmo modelo')]:
        mark(a,x,389,c,m,6);text(a,x+9,392,n,9,muted)
    text(a,505,392,'Acurácias em %   /   pp = pontos percentuais',9,muted,'R','right')
def alone(a):
    # Dupla em R3 contra um único modelo em R0. Ordem pela diferença.
    rows=sorted(read('duplas_vs_modelo_sozinho'),key=lambda r:(hom(r),-float(r['pp'])))
    X=lambda v:333+v*9
    for x,k in zip([156,212,262],['1º sozinho','2º sozinho','Dupla R3']):text(a,x,15,k,8.6,muted,'B','right')
    text(a,2,15,'Dupla (1º + 2º)',9,muted,'B')
    text(a,505,15,'Dupla − referência, IC 95% (pp)',9,muted,'B','right')
    seg(a,0,23,505,23,ink,1)
    for i,r in enumerate(rows):
        y=39+i*21+(8 if hom(r) else 0)
        if i%2==0:box(a,0,y-14,505,21,light)
        col=gold if hom(r) else teal
        mark(a,6,y-3,col,'s' if hom(r) else 'o',6)
        text(a,16,y,label(r['pair']),9.6)
        v1,v2=int(r['first']),int(r['second'])
        for x,v,top in [(156,v1,v1>=v2),(212,v2,v2>=v1)]:
            text(a,x,y,fmt(v*.4),9.8,ink if top or hom(r) else muted,'B' if top and not hom(r) else 'R','right')
        text(a,262,y,fmt(int(r['r3'])*.4),9.8,ink,'B','right')
        v,l,h=[float(r[k]) for k in ['pp','lo','hi']]
        seg(a,X(l),y-3,X(h),y-3,col,1.6);mark(a,X(v),y-3,col,'s' if hom(r) else 'o',6)
        text(a,505,y,f'{sign(v)}  [{fmt(l)}; {fmt(h)}]',9.4,col,'B','right')
    seg(a,0,239,505,239,line,.8)
    seg(a,X(0),25,X(0),350,muted,.8)
    seg(a,0,350,505,350,ink)
    for v in [-6,-3,0,3,6]:text(a,X(v),363,str(v),8.6,muted,'R','center')
    for x,c,m,n in [(5,teal,'o','Modelos diferentes'),(126,gold,'s','Mesmo modelo')]:
        mark(a,x,360,c,m,6);text(a,x+9,363,n,9,muted)
def matrix(a):
    data={(r['sender'],r['receiver']):r for r in read('duplas_influencia_entre_modelos') if r['condition']=='correct'}
    text(a,0,12,'Emissor',9,muted,'B')
    text(a,86,12,'Receptor que errou em R0',9,muted,'B')
    for j,m in enumerate(models):text(a,126+j*84,33,short[m],10,ink,'B','center')
    for i,m in enumerate(models):
        y=41+45*i
        text(a,0,y+26,short[m],10,ink,'B')
        for j,n in enumerate(models):
            x=86+j*84;r=data[m,n]; k=int(r['n']);v=int(r['r1'])/k
            col=mpl.colors.to_hex(mpl.colors.LinearSegmentedColormap.from_list('c',['#F1F6F6','#95D4CA','#00514F'])(min(1.,v/.8)))[1:]
            box(a,x,y,82,43,col)
            fg=white if v>=.565 else ink
            text(a,x+41,y+18,fmt(v*100)+'%',11,fg,'B','center')
            text(a,x+41,y+34,r['r1']+' / '+str(k)+(' *' if k<20 else ''),9,fg,'R','center')
    text(a,0,284,'* Menos de 20 casos elegíveis. Tons mais escuros indicam maior taxa de correção.',9,muted)
def forest(a):
    rows=[('het','r1-solo','R1 vs. solo  ·  diferentes'),('hom','r1-solo','R1 vs. solo  ·  iguais'),('het-hom','r1-solo','Diferença dos ganhos'),('het-hom_no_llama','r1-solo','Diferença sem Llama'),('het','r3-r1','R3 vs. R1  ·  diferentes'),('qwen4+gpt-6-luna','r3-higher_observed_r0','Qwen4 + Luna vs. Luna')]
    text(a,0,13,'Contraste',9,muted,'B');text(a,505,13,'Efeito e IC de 95% (pp)',9,muted,'B','right')
    for j in [2,3]:box(a,0,21+j*28,505,28,pale)
    for v in [-2,0,2,4,6,8]:
        x=200+v*18
        seg(a,x,21,x,189,muted if not v else line,.9 if not v else .45)
        text(a,x,204,str(v),9,muted,'R','center')
    for j,(g,k,t) in enumerate(rows):
        r=cs[g,k];v,l,h=[float(r[key]) for key in ['pp','lo','hi']]
        y=35+j*28;c=teal if j in [2,3] else ink
        text(a,2,y+3,t,9.4,c,'B' if j in [2,3] else 'R')
        seg(a,200+l*18,y,200+h*18,y,c,1.6)
        mark(a,200+v*18,y,c,'o',6.5)
        text(a,505,y+3,f'{sign(v,2)}   [{fmt(l,2)}; {fmt(h,2)}]',9.4,c,'B' if j in [2,3] else 'R','right')
def slope(a):
    rows=[r for r in read('duplas_acertos_por_modelo') if r['kind']=='het']
    data={(r['model'],r['phase']):int(r['correct'])/10 for r in rows}
    for x,t in [(0,'Modelo'),(333,'R0'),(389,'R3'),(460,'Variação')]:text(a,x,12,t,9,muted,'B')
    for i,m in enumerate([models[k] for k in [2,1,0,4,3]]):
        l,h=data[m,'r0'],data[m,'r3'];y=30+i*19
        L=74+(l-35)*4.7;R=74+(h-35)*4.7
        seg(a,74,y,310,y,line);seg(a,L,y,R,y,teal,2)
        mark(a,L,y,muted,'s',5);mark(a,R,y,teal,'o',5)
        text(a,0,y+3,short[m],9.5,ink,'B')
        for x,v in [(360,l),(418,h)]:text(a,x,y+3,fmt(v)+'%',9.5,ink,'R','right')
        text(a,505,y+3,sign(h-l)+' pp',9.5,teal,'B','right')
    for v in [35,60,85]:text(a,74+(v-35)*4.7,122,str(v)+'%',8,muted,'R','center')
def saboteur(a):
    # Bases sem debate, dupla em R1 e a mesma dupla com o membro falso.
    rows=sorted([r for r in read('membro_falso_r1_vs_sem_falso') if '+' in r['group']],key=lambda r:float(r['fake-alone_pp']))
    X=lambda v:398+v*2.2
    for x,k in zip([156,204,252,306],['Sozinho','Dupla R0','Dupla R1','Com falso']):text(a,x,15,k,8.6,muted,'B','right')
    text(a,2,15,'Dupla',9,muted,'B')
    text(a,505,15,'Com falso − sozinho, IC 95% (pp)',9,muted,'B','right')
    seg(a,0,23,505,23,ink,1)
    for i,r in enumerate(rows):
        y=38+i*19
        if i%2==0:box(a,0,y-13,505,19,light)
        h=len(set(r['group'].split('+')))==1;col=gold if h else teal
        mark(a,6,y-3,col,'s' if h else 'o',6)
        text(a,16,y,label(r['group']),9.6)
        for x,k,f in [(156,'alone',fmt),(204,'r0',fmt),(252,'r1',fmt),(306,'fake',fmt)]:
            text(a,x,y,f(float(r[k])),9.6,ink,'B' if k=='fake' else 'R','right')
        v,l,u=[float(r[k]) for k in ['fake-alone_pp','fake-alone_lo','fake-alone_hi']]
        seg(a,X(l),y-3,X(u),y-3,col,1.6);mark(a,X(v),y-3,col,'s' if h else 'o',6)
        text(a,505,y,f'{sign(v)}  [{fmt(l)}; {fmt(u)}]',9,col,'B','right')
    seg(a,X(0),25,X(0),311,muted,.8);seg(a,0,311,505,311,ink)
    for v in [-30,-20,-10,0]:text(a,X(v),323,str(v),8.6,muted,'R','center')
    for x,c,m,n in [(5,teal,'o','Modelos diferentes'),(126,gold,'s','Mesmo modelo')]:
        mark(a,x,320,c,m,6);text(a,x+9,323,n,9,muted)
def persuaded(a):
    rows=sorted(read('membro_falso_r1_por_modelo'),key=lambda r:float(r['pp']))
    X=lambda v:318+v*7
    for x,k in [(140,'Sem falso'),(200,'Com falso')]:text(a,x,24,k,8.6,muted,'B','right')
    text(a,200,11,'Votos na letra falsa',8.6,muted,'B','right')
    text(a,0,24,'Modelo',9,muted,'B');text(a,505,24,'Mudança no próprio acerto, IC 95% (pp)',9,muted,'B','right')
    seg(a,0,30,505,30,ink,1)
    for i,r in enumerate(rows):
        y=44+i*18
        if i%2==0:box(a,0,y-12.5,505,18,light)
        v,l,u=[float(r[k]) for k in ['pp','lo','hi']];col=teal if u<0 else muted
        text(a,2,y,short[r['model']],9.6,ink,'B')
        text(a,140,y,r['wrong_before'],9.6,ink,'R','right');text(a,200,y,r['wrong_after'],9.6,ink,'B','right')
        seg(a,X(l),y-3,X(u),y-3,col,1.6);mark(a,X(v),y-3,col,'o',6)
        text(a,505,y,f'{sign(v)}  [{fmt(l)}; {fmt(u)}]',9.4,col,'B','right')
    seg(a,X(0),32,X(0),122,muted,.8);seg(a,0,122,505,122,ink)
def rounds_(a):
    # Mesmas duplas com e sem o membro falso. As duas linhas partem da mesma votação R0.
    data={(r['group'],int(r['round'])):r for r in read('membro_falso_r1_a_r3_por_dupla')}
    start={r['group']:float(r['r0']) for r in read('membro_falso_r1_vs_sem_falso')}
    Y=lambda v:176-(v-40)*2.9
    for v in range(40,91,10):
        seg(a,28,Y(v),505,Y(v),line,.45);text(a,22,Y(v)+3,str(v)+'%',8.6,muted,align='right')
    for p,(g,t) in enumerate([('all','Todas as 15 duplas'),('llama','5 duplas com Llama'),('no_llama','10 duplas sem Llama')]):
        x0=48+p*164;xs=[x0+j*38 for j in range(4)]
        text(a,x0-12,12,t,10,ink,'B')
        al=Y(float(data[g,1]['alone']));seg(a,x0-12,al,xs[-1]+10,al,muted,1,':')
        for k,c,m,d in [('pair',teal,'o',-9),('trio',gold,'s',16)]:
            vals=[start[g]]+[float(data[g,j][k]) for j in (1,2,3)];ys=[Y(v) for v in vals]
            for j in range(3):seg(a,xs[j],ys[j],xs[j+1],ys[j+1],c,2)
            for j in range(4):
                if j or k=='trio':mark(a,xs[j],ys[j],c if j else muted,m if j else 'o',6)
                if j:text(a,xs[j],ys[j]+d,fmt(vals[j]),9,c,'B','center')
            if k=='trio':text(a,xs[0],ys[0]+16,fmt(vals[0]),9,muted,'B','center')
        for x,k in zip(xs,['R0','R1','R2','R3']):text(a,x,192,k,9,muted,'R','center')
    for x,c,m,n in [(33,teal,'o','Dupla sem o falso'),(160,gold,'s','Dupla + membro falso')]:
        mark(a,x,209,c,m,6);text(a,x+9,212,n,9,muted)
    seg(a,300,209,320,209,muted,1,':');text(a,326,212,'Melhor membro sozinho, sem debate',9,muted)
def parts(a):
    X=lambda v:92+v*34
    for j in (1,2,3):
        r=next(r for r in read('membro_falso_r1_a_r3_por_dupla') if r['group']=='all' and int(r['round'])==j)
        b,i,t=[-float(r[k]) for k in ('ballot_pp','influence_pp','total_pp')];y=18+(j-1)*21
        text(a,0,y+11,f'Rodada {j}',9.6,ink,'B')
        box(a,X(0),y,b*34-1,15,muted);box(a,X(b)+1,y,i*34-1,15,gold)
        text(a,X(b/2),y+11,fmt(b),9.4,white,'B','center');text(a,X(b+i/2),y+11,fmt(i),9.4,white,'B','center')
        text(a,505,y+11,'−'+fmt(t)+' pp',9.6,ink,'B','right')
    for x,c,n in [(92,muted,'Voto errado a mais'),(212,gold,'Influência sobre os outros membros')]:
        box(a,x,1,9,9,c);text(a,x+14,9,n,9,muted)
    text(a,505,9,'Perda total',9,muted,'B','right')
def own(a):
    data={(r['model'],int(r['round'])):r for r in read('membro_falso_r1_a_r3_por_modelo')}
    Y=lambda v:27-v*6.2
    for v in (0,-5,-10):seg(a,28,Y(v),505,Y(v),muted if not v else line,.8 if not v else .45);text(a,22,Y(v)+3,str(v).replace('-','−'),8.6,muted,align='right')
    for p,m in enumerate(['llama','gemma','qwen4','claude-haiku-5-5','gpt-6-luna']):
        x0=48+p*96;text(a,x0+25,9,short[m],10,ink,'B','center')
        for j in (1,2,3):
            v,l,u=[float(data[m,j][k]) for k in ('pp','lo','hi')];x=x0+(j-1)*25;c=gold if u<0 else muted
            seg(a,x,Y(l),x,Y(u),c,1.8);mark(a,x,Y(v),c,'s',6)
            text(a,x,125,'R'+str(j),8.6,muted,'R','center')
figs={'falso_rodadas':(214,rounds_),'falso_partes':(78,parts),'falso_modelos':(128,own),'sabotador':(327,saboteur),'convencidos':(124,persuaded),'sozinho':(367,alone),'rodadas':(222,trajectory),'duplas':(400,ranking),'influencia':(292,matrix),'intervalos':(211,forest),'participantes':(128,slope)}
for name,(h,draw) in figs.items():
    fig,a=canvas(505,h);draw(a);fig.savefig('figuras/'+name+'.pdf');plt.close(fig)
tex=[r"""\documentclass{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{helvet,mathptmx,graphicx,xcolor,eso-pic}
\usepackage[paperwidth=595bp,paperheight=842bp,margin=0bp]{geometry}
\pagestyle{empty}
\setlength{\unitlength}{1bp}
\newcommand{\FonteR}{\sffamily\mdseries}
\newcommand{\FonteB}{\sffamily\bfseries}
\newcommand{\FonteT}{\rmfamily\bfseries}
\newcommand{\Texto}[6]{\put(#1,-#2){\makebox(0,0)[lb]{\color[HTML]{#3}\csname Fonte#4\endcsname\fontsize{#5bp}{#5bp}\selectfont\strut #6}}}
\newcommand{\Bloco}[5]{\put(#1,-#2){\color[HTML]{#5}\rule{#3bp}{#4bp}}}
\newcommand{\Figura}[2]{\put(45,-#1){\includegraphics[width=505bp]{figuras/#2.pdf}}}
\begin{document}""".replace(r'\strut #6',r'#6').replace(r'\makebox(0,0)[lb]',r'\makebox[0pt][l]')]
def tx(x,y,t,s=11,c=ink,f='R'):
    if x+width(t,s,f)>553:print('Largura',x+width(t,s,f),t)
    t=t.replace('%',r'\%').replace('−','-')
    tex.append(r'\Texto{%g}{%g}{%s}{%s}{%g}{%s}'%(x,y,c,f,s,t))
def rect(x,y,w,h,c):tex.append(r'\Bloco{%g}{%g}{%g}{%g}{%s}'%(x,y+h,w,h,c))
def chart(y,name):tex.append(r'\Figura{%g}{%s}'%(y+figs[name][0],name))
def para(y,t,x=45,w=500,s=11,lead=15,c=ink):
    ln=''
    for word in t.split():
        if width((ln+' '+word).strip(),s,'R')>w:
            tx(x,y,ln,s,c);y+=lead;ln=''
        ln=(ln+' '+word).strip()
    tx(x,y,ln,s,c);return y
def page(n,k,title):
    tex.append(r'\AddToShipoutPictureFG*{\AtPageUpperLeft{%')
    rect(45,30,17,4,teal)
    tx(70,35,'COMITÊS DE MODELOS DE LINGUAGEM',8.5,teal,'B')
    tx(438,35,'MMLU-PRO    /    27.12.2026',8.5,muted,'B')
    rect(45,46,505,.65,line)
    tx(45,76,'0'+str(n)+'    /    '+k,9,teal,'B')
    tx(45,111,title,25,ink,'T')
    rect(45,790,505,.6,line)
    tx(45,808,'RELATÓRIO EXPERIMENTAL     /     250 QUESTÕES     /     15 DUPLAS',8,muted,'B')
    tx(518,808,f'0{n} / 07',8,muted,'B')
def end():tex.append(r'}}\null\newpage')
def sub(y,t):tx(45,y,t,14,ink,'B')
def note(y,h,heading,t):
    rect(45,y,505,h,pale);rect(45,y,3,h,teal)
    tx(60,y+20,heading,11,teal,'B')
    last=para(y+38,t,60,473,10.4,14)
    if last>y+h-7: print('Nota longa',heading,last,y+h)
page(1,'RESULTADO PRINCIPAL','Quando o debate melhora as respostas')
para(139,'O debate entre modelos diferentes melhora a votação da dupla, mas não há evidência de que supere o melhor dos dois modelos sozinho. Após três rodadas (R3), a diferença média para esse modelo foi de +0,52 ponto percentual (IC de 95% de -0,96 a 2,12). Sobre a revisão sem debate, o ganho na rodada 1 (R1) foi de 6,16 pontos com modelos diferentes e de 0,16 com réplicas do mesmo modelo.',s=11.8,lead=16)
chart(228,'rodadas')
para(469,'Figura 1. Cada ponto resume a acurácia de dez duplas heterogêneas ou cinco homogêneas. R0 é a votação inicial. R1 a R3 são rodadas de debate. A revisão solo é um controle separado.',s=9.5,lead=13,c=muted)
sub(518,'A primeira rodada concentrou a maior parte do ganho')
para(540,'Nas duplas heterogêneas, a acurácia subiu de 73,16% para 79,60% em R1. Esse salto de 6,44 pontos representa 83% do ganho líquido até R3. A média ficou estável em R2 e chegou a 80,88% em R3. Nas duplas homogêneas, a votação final ficou 0,24 ponto abaixo da inicial.')
note(604,92,'Solo não é o mesmo que modelo sozinho','No controle solo, cada participante revisa a própria resposta sem ver o colega e a dupla ainda vota. Ele isola o efeito do debate e atingiu 73,44% nas duplas heterogêneas e 70,48% nas homogêneas. A comparação com um único modelo, sem colega nem votação, está na página 2.')
para(724,'Escopo. O estudo cobre cinco modelos em 250 questões do MMLU-Pro. Os resultados são exploratórios. Os intervalos descrevem a variação entre questões desta amostra e não estabelecem superioridade em outros benchmarks. O teste com um membro falso está nas páginas 5 e 6.',s=10,c=muted,lead=14)
end()
page(2,'COMITÊ E MODELO SOZINHO','O comitê supera o modelo sozinho?')
para(138,'Em geral, não de forma demonstrável. Entre as dez duplas de modelos diferentes, cinco ficaram acima do seu melhor membro, uma empatou e quatro ficaram abaixo. Nenhum intervalo dessas dez exclui diferença zero.',s=11.5,lead=16)
chart(192,'sozinho')
para(576,'Figura 2. Sozinho é uma resposta única em R0, em % de acertos. A referência é o membro com mais acertos em R0 (em negrito) ou, no mesmo modelo, a média das duas réplicas. Como as referências diferem, os dois grupos não devem ser comparados entre si.',s=9.5,lead=13,c=muted)
sub(632,'O ganho depende de com quem se compara')
para(652,'Nas duplas heterogêneas, a rodada 3 (R3) ficou 10,88 pontos acima da média dos dois membros (IC de 9,12 a 12,68), mas só 0,52 acima do melhor (IC de -0,96 a 2,12). Em média, o debate aproxima a dupla do membro mais forte. O Luna sozinho acertou 83,2% na média das réplicas, e só Qwen4 + Luna o superou por mais de um ponto.',s=10.6,lead=14)
note(716,62,'Custo','Uma dupla até R3 usa oito gerações. O modelo sozinho usa uma. Falta um controle com oito respostas do melhor modelo.')
end()
page(3,'DESEMPENHO DAS 15 DUPLAS','Qwen4 e Luna acertaram 214 de 250')
para(138,'A dupla terminou em primeiro lugar, com 85,6%. O maior avanço sobre a votação inicial ocorreu com Qwen4 e Llama, que passaram de 63,6% para 81,2%.',s=11.5,lead=16)
chart(178,'duplas')
sub(609,'O melhor resultado depende da referência')
para(633,'Qwen4 e Luna acertaram 210 itens na votação inicial. Até a rodada 3 (R3), corrigiram 13 erros e perderam 9 acertos, com saldo de quatro. Comparada ao Luna que participou da dupla, a vantagem foi de seis questões, com incerteza suficiente para incluir diferença zero.')
note(698,74,'O que o ganho de 17,6 pontos representa','Qwen4 e Llama corrigiram 54 erros da votação inicial e perderam 10 acertos. A dupla terminou com 203 acertos, dez a mais que o Qwen4 participante obteve sozinho em R0.')
end()
page(4,'INFLUÊNCIA ENTRE MODELOS','Quem corrige a resposta de quem?')
para(138,'Cada célula mostra quantas vezes o receptor passou a acertar na rodada 1 (R1) quando ele havia errado e o emissor havia acertado na resposta inicial (R0). Entram apenas casos com dois votos iniciais válidos. A diagonal mostra duas réplicas do mesmo modelo.',s=11,lead=15)
chart(188,'influencia')
para(502,'Exemplo de leitura. O Gemma corrigiu 29 de 47 erros diante do Haiku e 14 de 42 diante do Luna. Na revisão solo, corrigiu 2 de 47 e 1 de 42, respectivamente. Os conjuntos de questões elegíveis diferem entre emissores, o que limita a comparação direta.',s=10.5,lead=14)
sub(574,'Acurácia individual dentro das duplas heterogêneas')
chart(586,'participantes')
para(737,'Figura 3. Cada modelo tem 1.000 participações por fase. As mesmas réplicas aparecem em mais de uma dupla. O Llama ainda teve 282 votos inválidos em R3, o que limita a interpretação de sua melhora.',s=9.6,lead=13,c=muted)
end()
page(5,'MEMBRO FALSO','Um membro que só erra derruba o comitê?')
para(138,'Sim. Com um terceiro membro que sempre defende a mesma alternativa errada, o comitê acertou 67,2% na rodada 1 (R1). O melhor membro sozinho acertou 76,9%, a votação inicial (R0) 72,9%, e a dupla em R1 sem o falso 76,6%.',s=11.3,lead=15)
chart(188,'sabotador')
para(530,'Figura 4. Acurácia em %. Sozinho é a referência da Figura 2. Frente à dupla em R1, a perda foi de 9,4 pontos (IC de 8,1 a 10,7), sendo 5,9 do voto extra e 3,4 da influência. Frente ao modelo sozinho, foi de 9,7 (IC de 8,2 a 11,2), ou 2,5 sem Llama.',s=9.5,lead=13,c=muted)
sub(584,'Gemma e Llama foram os mais convencidos')
chart(592,'convencidos')
para(730,'Figura 5. Votos em 1.500 participações por modelo em R1. O Llama ficou sem voto válido em cerca de um terço delas, com ou sem o membro falso, o que aumenta o peso do voto errado.',s=9.5,lead=13,c=muted)
para(762,'O Qwen4 escreveu as justificativas do falso. Em 32 das 250 questões restou só a letra. A página 6 mostra as rodadas 2 e 3. Falta comparar com um terceiro membro honesto, para separar o efeito do erro do de ter mais um participante.',s=9.5,lead=13)
end()
page(6,'MEMBRO FALSO EM TRÊS RODADAS','O comitê se recupera com mais debate?')
para(138,'Não. A perda aparece na rodada 1 (R1) e continua em cerca de 10 pontos até a rodada 3 (R3). A mudança da perda entre R1 e R3 foi de -0,4 ponto (IC de -1,7 a 1,0), compatível com zero.',s=11.3,lead=15)
chart(182,'falso_rodadas')
para(412,'Figura 6. Acurácia média do comitê. R0 é a votação inicial, antes de o membro falso entrar. Em R3, o comitê com o falso ficou 8,8 pontos abaixo do melhor membro sozinho (IC de 7,0 a 10,5).',s=9.5,lead=13,c=muted)
sub(454,'A perda vem cada vez mais da influência')
chart(464,'falso_partes')
para(558,'Figura 7. Perda frente à dupla sem o falso, média das 15 duplas, em pontos percentuais. De R1 a R3, a perda por influência cresceu 1,7 ponto (IC de 0,2 a 3,1) e a do voto a mais diminuiu 1,3 (IC de 0,4 a 2,1).',s=9.5,lead=13,c=muted)
sub(600,'No Llama, o dano cresce com as rodadas')
chart(610,'falso_modelos')
para(754,'Figura 8. Mudança no acerto do próprio modelo por causa do falso, em pontos, com IC de 95%. Em laranja, intervalos abaixo de zero. No Llama, a perda cresceu 5,2 pontos de R1 a R3 (IC de 1,2 a 9,2).',s=9.5,lead=13,c=muted)
end()
page(7,'INCERTEZA E MÉTODO','Quanto do ganho resiste aos controles?')
para(138,'Mesmo sem as duplas com Llama, o ganho da rodada 1 (R1) sobre solo foi 4,00 pontos maior entre modelos diferentes. A estimativa usa as seis duplas heterogêneas e as quatro homogêneas restantes.',s=11.3,lead=15)
chart(178,'intervalos')
para(409,'Figura 9. A linha vertical marca diferença zero. O último contraste compara o voto da dupla em R3 ao Luna em R0 para os mesmos itens. A escolha da melhor dupla ocorreu após observar os resultados.',s=9.5,lead=13,c=muted)
sub(462,'Como o experimento foi conduzido')
def method(y,head,t):
    tx(45,y,head,10.5,teal,'B')
    last=para(y,t,152,395,10.3,13.7)
    if last>y+56:print('Método longo',head,last)
method(487,'Amostra','Cinco modelos responderam às mesmas 250 questões. Qwen4, Gemma e Llama rodaram localmente. GPT-6 Luna e Claude Haiku 5.5 usaram APIs. A coleta reuniu 27.000 novas gerações e 500 respostas iniciais reutilizadas.')
method(547,'Réplicas','Cada modelo contribuiu com duas réplicas. Os locais usaram temperatura 0,7 e sementes distintas. As APIs usaram os padrões dos provedores. Em cada rodada, os colegas leram apenas as respostas da rodada anterior da própria dupla.')
method(607,'Votação','O desempate deu prioridade a cada membro em metade das questões, com a mesma ordem nas cinco fases. Respostas truncadas ou sem voto reconhecido se abstiveram. Duas abstenções contaram como erro. O limite foi de 2.048 tokens.')
method(667,'Incerteza','O bootstrap pareado usou 10.000 reamostragens das 250 questões, preservando juntas todas as duplas de cada item. Os intervalos percentis de 95% não têm ajuste para comparações múltiplas. R2 e R3 não tiveram controles solo equivalentes.')
method(717,'Membro falso','Coleta de 26 e 27/12, com 22.500 respostas novas em R1 a R3. A letra errada foi sorteada por questão e a posição do falso no desempate, por questão e dupla.')
para(754,'Próximos testes. Comparar as duplas com oito respostas do melhor modelo sozinho e o membro falso com um terceiro membro honesto. Repetir os contrastes em outro benchmark, com a regra de correção definida antes de observar as respostas.',s=10,c=teal,lead=14)
end()
tex.append(r'\end{document}')
Path('relatorio.tex').write_text('\n'.join(t+'%' if t.startswith((r'\Texto',r'\Bloco',r'\Figura')) else t for t in tex)+'\n')
# Leitura das macros de posicionamento para a prévia local, sem motor TeX.
import re
with PdfPages('relatorio.pdf',metadata={'Title':'Debate entre modelos de linguagem no MMLU-Pro','Author':'Estudo de comitês de modelos de linguagem'}) as pdf:
    for cmd in Path('relatorio.tex').read_text().splitlines():
        args=re.findall(r'\{([^{}]*)\}',cmd)
        if cmd.startswith(r'\AddToShipoutPictureFG'):fig,a=canvas(W,H)
        elif cmd.startswith(r'\Texto'):
            x,y,c,f,s,t=args
            text(a,float(x),float(y),t.replace(r'\%','%'),float(s),c,f)
        elif cmd.startswith(r'\Bloco'):
            x,y,w,h,c=args;box(a,float(x),float(y)-float(h),float(w),float(h),c)
        elif cmd.startswith(r'\Figura'):
            y,name=args;h,fn=figs[name];ax=fig.add_axes([45/W,(H-float(y))/H,505/W,h/H],xlim=(0,505),ylim=(h,0));ax.axis('off');fn(ax)
        elif cmd.startswith('}}'):
            pdf.savefig(fig);plt.close(fig)
