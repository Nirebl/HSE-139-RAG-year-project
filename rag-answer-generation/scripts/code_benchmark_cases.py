PILOT = {
    "half_marker": {
        "id": 65860572, "fixture": "Standard imports; answer supplies points.",
        "oracle": "Two differently colored complementary marker paths at the same point; partial property check for circular scatter markers.",
        "positive": "plt.scatter([1], [1], s=500, c='red', marker=MarkerStyle('o', fillstyle='left'))\nplt.scatter([1], [1], s=500, c='blue', marker=MarkerStyle('o', fillstyle='right'))",
        "negative": "plt.scatter([1], [1], s=500, c='red', marker=MarkerStyle('o', fillstyle='left'))",
    },
    "categorical": {
        "id": 66579313, "fixture": "Question DataFrame: col1=a,a,b,b,b; col2=1,3,1,5,3. Standard imports.",
        "oracle": "Five plotted observations at category ticks a and b, with original y-values; one tick per category.",
        "positive": "plt.scatter(df.col1, df.col2)",
        "negative": "plt.scatter(range(5), df.col2)\nplt.xticks([0, 1], ['a', 'b'])",
    },
    "projection": {
        "id": 67372177, "fixture": "Question coordinates p1=(1,5), p2=(6,7), p3=(0,0), C=-23. Standard imports.",
        "oracle": "A plotted point equals the independently computed orthogonal projection (-46/29,115/29).",
        "positive": "p1=np.array([1.,5.]); p2=np.array([6.,7.]); p3=np.zeros(2)\nd=p2-p1\np=p1+np.dot(p3-p1,d)/np.dot(d,d)*d\nplt.scatter(*p)",
        "negative": "A=y2-y1; B=x2-x1\nx=x3-A*(A*x3+B*y3+C)/(A*A+B*B)\ny=y3-B*(A*x3+B*y3+C)/(A*A+B*B)\nplt.scatter(x,y)",
    },
    "quiver": {
        "id": 68618634, "fixture": "Question O=[0,0], V=[2,1]. Standard imports; Agg canvas 640x480 unless answer changes it.",
        "oracle": "Rendered quiver arrow exists and its tip in data coordinates is (2,1), tolerance .03; a line without an arrowhead does not suffice.",
        "positive": "plt.quiver(0,0,2,1,angles='xy',scale_units='xy',scale=1)\nplt.xlim(-3,3)\nplt.ylim(-3,3)",
        "negative": "plt.quiver(0,0,2,1,units='xy',scale=1)\nplt.xlim(-3,3)\nplt.ylim(-3,3)",
    },
    "ticks": {
        "id": 68834194, "fixture": "191 fixed feature names, importances, standard deviations and sorted indices; existing horizontal bar chart, as in question context. Standard imports.",
        "oracle": "All 191 bar positions have the corresponding feature-name tick label.",
        "positive": "ax.set_yticks(range(len(feature_names)))\nax.set_yticklabels(feature_names[idx_gini])",
        "negative": "ax.set_yticklabels(feature_names[idx_gini])",
    },
    "horizontal_labels": {
        "id": 68981242, "fixture": "Standard imports; answer supplies its own example bars.",
        "oracle": "Every horizontal bar has its numeric value near the right endpoint, vertically within that bar and within the figure.",
        "positive": "fig,ax=plt.subplots()\nbars=ax.barh(['A','B','C'],[150,80,10])\nax.bar_label(bars,padding=3)\nax.set_xlim(0,180)",
        "negative": "fig,ax=plt.subplots()\nax.barh(['A','B','C'],[150,80,10])",
    },
    "centered_colors": {
        "id": 69707509, "fixture": "Question normal/uniform random x,y, 100 points, seed42; original scatter s supplied only for a patch without scatter creation. Standard imports.",
        "oracle": "A colorbar exists, zero maps to the midpoint, and scatter facecolors follow the same normalization and colormap.",
        "positive": "fig,ax=plt.subplots()\nnorm=matplotlib.colors.TwoSlopeNorm(vcenter=0,vmin=y.min(),vmax=y.max())\ns=ax.scatter(x,y,c=y,cmap='RdBu',norm=norm)\nfig.colorbar(s,ax=ax)",
        "negative": "fig,ax=plt.subplots()\nax.scatter(x,y,c=y,cmap='RdBu')\nnorm=matplotlib.colors.TwoSlopeNorm(vcenter=0,vmin=y.min(),vmax=y.max())\nsm=plt.cm.ScalarMappable(norm=norm,cmap='RdBu')\nfig.colorbar(sm,ax=ax)",
    },
    "vertical_labels": {
        "id": 70859757, "fixture": "Original question a,b,c lists (24 elements). Standard imports.",
        "oracle": "Each bar has its value centered within 3 pixels and rotated 90 degrees; no assessment of the secondary line series.",
        "positive": "fig,ax=plt.subplots(figsize=(12,6))\nbars=ax.bar(c,a)\nax.bar_label(bars,label_type='center',rotation=90)",
        "negative": "fig,ax=plt.subplots(figsize=(12,6))\nbars=ax.bar(c,a)\nax.bar_label(bars,label_type='center')",
    },
}

CASES = {v['id']: {**v, 'name': k, 'legacy': True} for k, v in PILOT.items()}


def add(qid, name, setup, positive, negative, oracle, note=''):
    CASES[qid] = dict(id=qid, name=name, setup=setup, positive=positive, negative=negative, oracle=oracle,
                      adaptation=note, legacy=False)


add(65541863, 'axes_projections', "X=np.array([1.,2.]); Y=2*X; Xp=1.7; Yp=3.4; x=Xp; y=Yp\nfig,ax=plt.subplots(); ax.plot(X,Y); ax.plot(Xp,Yp,'o')",
    "ap={'arrowstyle':'-','ls':'--'}\nax.annotate(str(x),xy=(x,y),xytext=(x,0),textcoords=ax.get_xaxis_transform(),arrowprops=ap,va='top',ha='center')\nax.annotate(str(y),xy=(x,y),xytext=(0,y),textcoords=ax.get_yaxis_transform(),arrowprops=ap,va='center',ha='right')",
    "ax.vlines(Xp,min(Y),Yp); ax.hlines(Yp,min(X),Xp)",
    'Horizontal and vertical guides join the selected point to the visible axes boundaries; axis values are annotated.',
    'Undefined X/Y/Xp/Yp replaced by the accepted-answer example. Original malformed line is not executed as fixture.')

add(65781401, 'bar_edges', "fig,ax=plt.subplots(); bars=ax.bar([0,1,2],[3,5,4],color='turquoise')",
    "for bar in bars:\n x,y=bar.get_xy(); w,h=bar.get_width(),bar.get_height()\n ax.plot([x+w,x+w],[y,y+h],color='black')",
    "for bar in bars: bar.set_edgecolor('black')",
    'Every bar has a black right-side segment while its rectangle does not have a black border on all sides.',
    'Three deterministic bars replace the random example; the property is independent of bar heights.')

add(67023749, 'pie_annotations', "labels=['Section '+str(i) for i in range(1,6)]; sizes=[20]*5\nfig,ax=plt.subplots(); wedges,texts=ax.pie(sizes)",
    "for p,label in zip(wedges,labels):\n a=np.deg2rad((p.theta1+p.theta2)/2); v=np.array([np.cos(a),np.sin(a)])\n ax.annotate(label,xy=.75*v,xytext=1.3*v,arrowprops={'arrowstyle':'->'})",
    "for i,label in enumerate(labels): ax.text(i,1.3,label)",
    'Five labels have arrows pointing inside their corresponding wedges, with text outside the pie.')

add(67074374, 'rank_segments', "data=np.array([1,4,2,5]); marker_width=.5\nvazio=pd.DataFrame([[1,1,1,1,1,2,2],[2,2,4,4,5,1,1],[4,4,3,5,6,10,10]],index=['P01-INV-1-1','P01-INV-1-2','P01-INV-1-3'],columns=['27/03/21','28/03/21','29/03/21','30/03/21','31/03/21','01/04/21','02/04/21']); dia=vazio.columns[-1]; dfPlot=vazio; df=vazio\nfig,ax=plt.subplots()",
    "def energy_rank(data,marker_width=.5,color='blue'):\n x=np.arange(1,len(data)+1)\n h=np.array([x-marker_width/2,data,x+marker_width/2,data]).T.reshape(-1,2,2)\n d=np.array([x[:-1]+marker_width/2,data[:-1],x[1:]-marker_width/2,data[1:]]).T.reshape(-1,2,2)\n return [plt.gca().add_collection(LineCollection(h)),plt.gca().add_collection(LineCollection(d))]",
    "def energy_rank(data,marker_width=.5,color='blue'):\n y=np.repeat(data,2); x=np.empty_like(y); x[::2]=np.arange(1,len(data)+1)-marker_width/2; x[1::2]=np.arange(1,len(data)+1)+marker_width/2\n return [plt.Line2D(x,y)]",
    'energy_rank on integer data produces horizontal segments of width .5 and diagonal connections, without zero-width plateaus.',
    'Callable solutions are invoked on [1,4,2,5]. The table in the question supplies a separate DataFrame fixture.')

add(67203338, 'fuzzy_guides', "x=np.linspace(130,150,1000); y=np.maximum(0,np.minimum((x-133.3)/(140-133.3),(147-x)/(147-140))); max_x=x[y.argmax()]; max_y=y.max()\nfig,ax=plt.subplots(); ax.plot(x,y)",
    "ax.set_xlim(ax.get_xlim()); xp,yp=ax.transLimits.transform((max_x,max_y))\nax.axvline(max_x,ymin=0,ymax=yp); ax.axhline(max_y,xmin=0,xmax=xp)",
    "ax.axvline(max_x); ax.axhline(max_y)",
    'Guide segments end at the triangular membership peak and start at the visible left/bottom boundaries.',
    'fuzzylab.trimf is supplied by its analytic triangular formula; plotting code is unchanged.')

add(67235997, 'hist_colorbar', "df=pd.DataFrame(np.random.default_rng(42).normal(size=(100,12))); orig_star_teff=[4308.,5112.,4240.,4042.,4411.,4100.,4511.,4738.,4630.,4870.,4442.,4845.]; cmap=plt.cm.plasma; mpl=matplotlib\norig_star_teff_norm=(np.array(orig_star_teff)-4000)/(max(orig_star_teff)-4000); color_list=cmap(orig_star_teff_norm); color_list2=[matplotlib.colors.to_hex(c) for c in color_list]\nplt.rcParams['axes.prop_cycle']=plt.cycler(color=color_list); ax=df.plot.hist(subplots=True,bins=12,layout=(3,4),legend=False); fig=plt.gcf()",
    "norm=plt.Normalize(4000,max(orig_star_teff)); plt.rcParams['axes.prop_cycle']=plt.cycler(color=cmap(norm(orig_star_teff)))\naxs=df.plot.hist(subplots=True,layout=(3,4),legend=False)\nplt.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=list(axs.flat))",
    "axs=df.plot.hist(subplots=True,layout=(3,4),legend=False)",
    'Twelve histogram colors agree with a displayed colorbar mapping temperatures from 4000 to max.',
    'shortlist_temp.dat is represented by a fixed 100x12 DataFrame, also available through a local read_csv fixture.')

add(67562627, 'line_styles', "linestyles=['-','-','--','-','--','-','--']; df=pd.DataFrame(np.arange(42).reshape(6,7)); new_df_brindabella=pd.DataFrame(np.arange(96).reshape(12,8),index=pd.date_range('2021-01-01',periods=12,freq='MS'),columns=['est_fmc','1h_surface','1h_profile','10h_fuel stick','100h debri','Daviesia','Eucalyptus','obs_fmc_mean']); cmap=plt.cm.viridis\nfig,ax=plt.subplots()",
    "ax.set_prop_cycle(plt.cycler(linestyle=linestyles)); df.plot(ax=ax)",
    "df.plot(ax=ax)",
    'The first seven plotted series have the seven requested solid/dashed styles in order; an eighth series is not assigned an invented target style.',
    'Question has eight columns but specifies seven styles; the oracle covers only the specified seven.')

add(67853067, 'dna_walk', "dna_seq='GGACTTCCCTATGGTGCTAACAAAGAGGCAGACAAA'; x=y=0; x_values=[0]; y_values=[0]\nfor b in dna_seq:\n dx,dy={'G':(1,0),'C':(-1,0),'T':(0,1),'A':(0,-1)}[b]; x+=dx; y+=dy; x_values.append(x); y_values.append(y)\nfig,ax=plt.subplots()",
    "p=np.array([x_values,y_values]).T; seg=np.stack([p[:-1],p[1:]],axis=1); colors=[{'A':'red','T':'green','G':'blue','C':'orange'}[b] for b in dna_seq]\nax.add_collection(LineCollection(seg,colors=colors)); ax.autoscale()",
    "ax.plot(x_values,y_values,color='green')",
    'Every DNA step has the correct displacement and a consistent base-specific color; four bases use four distinct colors. Small perpendicular shifts for overlapping segments are allowed.')

EMP = "data={'Cardiology':[0,2,1,0,3,0,0],'Genetics':[1,4,3,1,3,1,1],'Imaging':[34,74,70,38,68,18,33],'Labs':[63,130,131,66,130,32,68],'Pathology':[2,5,10,4,8,3,6]}; df=pd.DataFrame(data,index=['Finance','HR','IT','Marketing','Medical','Operations','Sales']).T; df.index.name='Business Unit'; fig,ax=plt.subplots(1,5,figsize=(22,6)); iax=iter(ax)"
add(68639538, 'subplot_percentages', EMP,
    "axes=df.T.plot.bar(subplots=True,layout=(1,5),figsize=(22,6))\nfor ax in axes.flat:\n ax.set_title(ax.get_title(),fontsize=24); ax.legend(fontsize=15); bars=ax.containers[0]; total=sum(b.get_height() for b in bars); ax.bar_label(bars,labels=[f'{100*b.get_height()/total:.0f}%' for b in bars])",
    "axes=df.T.plot.bar(subplots=True,layout=(1,5))",
    'Five department plots have enlarged titles and legends plus correct per-business-unit percentage labels on all seven bars.',
    'The numeric table is transcribed from the question. Percentages use business-unit totals, an explicit option in the accepted answer.')

add(68811482, 'step_interpolation', "x=[1,2,3,4,5]; y=[1,3,2,3,1]",
    "fig,axs=plt.subplots(4)\nfor ax,ds in zip(axs,['default','steps-pre','steps-mid','steps-post']): sns.lineplot(x=x,y=y,ax=ax,drawstyle=ds)",
    "sns.lineplot(x=x,y=y)",
    'At least one step-interpolated line is rendered with finite nonempty geometry, demonstrating an available non-linear drawstyle.',
    'Data comes from accepted answer; this checks the demonstrated step interpolation, not a claim that seaborn implements splines.')

add(69409099, 'heatmap_pad', "Granger=pd.DataFrame(np.arange(120).reshape(20,6)); Granger2=Granger.copy(); Granger_colnames=list(Granger); Granger_rownames=list(Granger.index); rvb='viridis'\nfig,ax=plt.subplots(figsize=(6,20))",
    "sns.heatmap(Granger2,ax=ax,cbar_kws={'orientation':'horizontal','pad':.02})",
    "sns.heatmap(Granger2,ax=ax,cbar_kws={'orientation':'horizontal'})",
    'A horizontal colorbar is below the heatmap with a nonnegative gap at most 5% of figure height.',
    'Missing Granger data and the optional online flights example are provided by deterministic local fixtures.')

add(69811249, 'corner_text', "data=pd.DataFrame(np.arange(15).reshape(3,5),index=['Supercalifragilisticexpialidocious',\"Humuhumunukunukuapua'a\",'Hippopotomonstrosesquipedaliophobia'])\nfig,ax=plt.subplots(figsize=(10,6)); sns.heatmap(data,ax=ax)",
    "fig.subplots_adjust(left=.4,right=.8,top=.8,bottom=.2); fig.canvas.draw(); boxes=[a.get_tightbbox(fig.canvas.get_renderer()) for a in fig.axes]; box=matplotlib.transforms.Bbox.union(boxes).transformed(fig.transFigure.inverted())\nfor xx,yy,t,ha,va in [(box.x0,box.y1,'GHI','left','bottom'),(box.x0,box.y0,'JKL','left','top'),(box.x1,box.y1,'ABC','right','bottom'),(box.x1,box.y0,'DEF','right','top')]: fig.text(xx,yy,t,ha=ha,va=va)",
    "for xx,yy,t in [(0,1,'GHI'),(0,0,'JKL'),(1,1,'ABC'),(1,0,'DEF')]: ax.text(xx,yy,t,transform=ax.transAxes)",
    'Four corner labels frame the complete plot including long y-labels, have matching left/right alignment and lie within the figure.',
    'Fixed matrix replaces random data; JKL/KLM spelling variants are accepted.')

add(70781940, 'symbolic_point', "x=sympy.symbols('x'); f=(x**2-4)**2/8-1; plot=sympy.plot",
    "plot(f,(x,0,3),markers=[{'args':[2,-1],'marker':'s'}])",
    "plot(f,(x,0,3)); plt.figure(); plt.scatter(2,-1)",
    'The polynomial curve on [0,3] and the point (2,-1) are present on the same Axes.')

add(73632991, 'prime_ticks', "matrix_size=200; matrix=np.zeros((200,200)); matrix[0,1]=matrix[1,0]=17; sieve=sympy.sieve; prime=sympy.prime; max_prime=prime(matrix_size+2); axis_labels=list(sieve.primerange(3,max_prime)); fig,ax=plt.subplots(); matrix_plot=ax.matshow(matrix)",
    "ticks=list(range(0,199,22))+[199]; labels=[axis_labels[i] for i in ticks]\nax.set_xticks(ticks,labels); ax.set_yticks(ticks,labels)",
    "ax.set_xticklabels(axis_labels); ax.set_yticklabels(axis_labels)",
    'Both matrix axes map tick positions to the correct odd primes, including first and last cells.',
    'An elliptic_curves.csv fixture contains the finite rows shown in the question; arbitrary source paths are resolved only for this known file.')

add(70041798, 'rounded_inset', "fig,e=plt.subplots(figsize=(10,5)); a=e.inset_axes([.1,.1,.1,.2]); b=e.inset_axes([.3,.1,.1,.2]); ax_a=a; ax_b=b; ax_e=e; ax=a",
    "for s in a.spines.values(): s.set_visible(False)\np=matplotlib.patches.FancyBboxPatch((0,0),1,1,boxstyle='round,pad=0,rounding_size=.2',transform=a.transAxes,clip_on=False,fc='white',ec='black'); a.add_patch(p); a.patch=p",
    "a.tick_params(length=0)",
    'An inset has a rounded FancyBboxPatch border and its original square spines are hidden.')

add(70588196, 'remove_gridline', "FSH_axis=[10,40,100]; x_value=[0,0,1,3,2]; y_value=[0,0,2,2,3]; z_value=[0,0,2,1,1]\nfig,ax=plt.subplots(); ax.set_xlim(0,105); ax.set_ylim(0,10); ax.grid(); fig.canvas.draw()",
    "ax.get_ygridlines()[-1].set_visible(False)",
    "ax.grid(False)",
    'The y=10 major gridline is invisible while at least two interior major gridlines remain visible.')

add(71214190, 'rotated_annotation', "xyfrom=[np.pi/2,1]; xyto=[2*np.pi,0]; text='$sample$'; midx=(xyfrom[0]+xyto[0])/2; midy=.5; fig,ax=plt.subplots(); x=np.linspace(0,2*np.pi,100); ax.plot(x,np.sin(x))",
    "rotn=np.degrees(np.arctan2(-1,1.5*np.pi)); ax.text(midx,midy,text,rotation=rotn,transform_rotates_text=True,rotation_mode='anchor')",
    "ax.text(midx,midy,text,rotation=np.degrees(np.arctan2(-1,1.5*np.pi)))",
    'The annotation rotation matches the line angle in display coordinates after rendering, within 1 degree.')

add(71236002, 'colorbar_label', "da=xr.DataArray(np.arange(20).reshape(4,5),coords={'y':[0,.2,.7,1.],'x':[4.,3.9,3.8,3.6,3.4]},dims=['y','x'],name='Sa'); fig,ax=plt.subplots(); mesh=da.plot(ax=ax); quadmesh=mesh",
    "mesh.colorbar.set_label('This is the new label')",
    "mesh.colorbar.set_label('Sa')",
    'A visible colorbar label has been changed from the DataArray name Sa to a nonempty new label.',
    'A small uneven-grid DataArray replaces unavailable original values.')

add(71450581, 'inset_padding', "fig,ax=plt.subplots(figsize=(5,7)); ax.add_patch(matplotlib.patches.Rectangle((0,0),5,7,color='yellow')); inset_axes=mpl_inset_axes",
    "iax=inset_axes(ax,width=1,height=1,bbox_transform=ax.transAxes,bbox_to_anchor=(0,.55),loc=3,borderpad=0)",
    "iax=inset_axes(ax,width=1,height=1,bbox_transform=ax.transAxes,bbox_to_anchor=(0,.55),loc=3)",
    'Inset and parent left spines coincide in display coordinates, within one pixel.')

add(72976310, 'overlapping_grid', "fig,ax=plt.subplots(); ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO)); ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.set_xlim(datetime(2021,9,1),datetime(2022,1,1)); ax.xaxis.grid(which='minor')",
    "ax.xaxis.remove_overlapping_locs=False",
    "ax.xaxis.remove_overlapping_locs=True",
    'The Monday 2021-11-01 has a visible minor gridline despite coinciding with a major monthly tick.')

add(73538839, 'wide_top_subplot', "plt.figure(figsize=(12,6))",
    "ax1=plt.subplot(2,3,(1,3)); ax2=plt.subplot(2,3,4); ax3=plt.subplot(2,3,5); ax4=plt.subplot(2,3,6)",
    "ax1=plt.subplot(2,1,2); ax2=plt.subplot(2,3,1); ax3=plt.subplot(2,3,2); ax4=plt.subplot(2,3,3)",
    'One wide upper Axes spans three nonoverlapping, equal-height lower Axes.')

add(74804068, 'anchored_inset', "fig,ax=plt.subplots(); iax=ax.inset_axes([0,.8,.2,.2]); iax.set_aspect('equal')",
    "iax.set_aspect('equal',anchor='NW')",
    "iax.set_aspect('equal')",
    'Inset has equal data aspect and its upper-left corner matches the parent upper-left corner.')

add(75664404, 'hex_colors', "color_map=branca.colormap.linear.PuRd_09.scale(0,250); colormap=color_map.to_step(index=[0,10,20,50,70,90,120,200])",
    "out=[matplotlib.colors.to_hex(c) for c in colormap.colors]",
    "out=['#000000']*len(colormap.colors)",
    'A returned variable or printed list contains the seven expected hex colors in order.')

add(75837715, 'scientific_labels', "df=pd.DataFrame({'name':['experiment1','experiment2'],'reads':[15000,12000],'positiveEvents':[40,60]}); df['proportianPositive']=df.positiveEvents/df.reads; fig,ax=plt.subplots(); p=sns.barplot(data=df,x='name',y='positiveEvents',ax=ax)",
    "p.bar_label(p.containers[0],labels=[f'{v:.2E}' for v in df.proportianPositive])",
    "p.bar_label(p.containers[0],labels=df.proportianPositive)",
    'Both proportion labels use scientific notation and encode 40/15000 and 60/12000, rather than bar heights.')

add(77357723, 'tenor_spacing', "temp='''tenor,yield\n1M,5.381\n3M,5.451\n6M,5.505\n1Y,5.393\n5Y,4.255\n10Y,4.109\n'''; data=pd.read_csv(io.StringIO(temp))",
    "data['Month']=data.tenor.map(lambda v:int(v[:-1])*(12 if v[-1]=='Y' else 1)); ax=data.plot(x='Month',y='yield'); ax.set_xticks(data.Month,data.tenor)",
    "plt.plot(data.tenor,data['yield'])",
    'Six yield observations use x positions proportional to 1,3,6,12,60,120 months and matching tenor tick labels.')

add(65981684, 'scatter_names', "df=pd.DataFrame({'Player':['Ada','Ben','Cy'],'Squad':['A','B','C'],'Min':[1800,1900,2000],'SoTA':[30,50,70],'Saves':[20,35,60]},index=[2,5,9]); fig,ax=plt.subplots(); ax.scatter(df.Saves,df.SoTA)",
    "for x,y,t in zip(df.Saves,df.SoTA,df.Player): ax.text(x,y,t)",
    "for i,t in enumerate(df.Player): ax.text(i,i,t)",
    'All player names annotate their corresponding scatter point coordinates; nonconsecutive DataFrame indices are retained.',
    'External football HTML is replaced by three fixed players with nonconsecutive indices; network access is never needed.')

add(66592772, 'dataframe_hexbin', "df=pd.DataFrame({'sex':['M']*12,'length':np.linspace(.2,.8,12),'diameter':np.linspace(.1,.6,12),'height':np.linspace(.05,.2,12),'whole_weight':np.linspace(.5,2,12),'shucked_weight':np.linspace(.2,1,12),'viscera_weight':np.linspace(.1,.5,12),'shell_weight':np.linspace(.1,1,12),'rings':np.arange(12)+2}); data=df.copy()",
    "plt.hexbin(x='shell_weight',y='rings',data=df)",
    "plt.scatter(df.shell_weight,df.rings)",
    'A hexagonal bin collection is produced with nonzero bin counts summing to the number of input rows.',
    'Dataset.data is replaced by a deterministic 12-row abalone-shaped fixture.')

add(66682484, 'datetime_limits', "data=pd.DataFrame({'c':np.linspace(1.3,1.4,72),'volume':np.arange(72)+1},index=pd.date_range('2020-01-15',periods=72,freq='h')); fig,(ax1,ax2)=plt.subplots(2,sharex=True); ax1.plot(data.index,data.c); ax2.plot(data.index,data.volume); ax=ax1",
    "ax1.set_xlim(pd.Timestamp('2020-01-16'),pd.Timestamp('2020-01-17'))",
    "ax1.set_xlim(pd.Timestamp('2020-01-15'),pd.Timestamp('2020-01-18'))",
    'The shared date axis is limited exactly to 2020-01-16 through 2020-01-17.')

add(67002731, 'vline_data_units', "x=.4; fig,(ax1,ax2)=plt.subplots(1,2); ax1.set_ylim(-1,1); ax2.set_ylim(-1,1); ax=ax1",
    "ax1.vlines(x,.25,.5)",
    "ax1.axvline(x,ymin=.25,ymax=.5)",
    'A vertical segment on the left subplot spans y=.25 to .5 in data coordinates.')

add(68229366, 'millions_axis', "df2=pd.DataFrame({'release_year':[2000,2001,2002],'revenue_adj':[50e6,100e6,150e6]}); average_revenue=df2.groupby('release_year').revenue_adj.mean(); y_pos=np.arange(3); fig,ax=plt.subplots(); ax.barh(y_pos,average_revenue)",
    "ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x,pos:f'{x/1e6:.1f}'))",
    "ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x,pos:f'{x/1e8:.1f}'))",
    'Displayed x-axis values at bar endpoints represent millions, via formatter or rescaled input, without a residual scientific offset.')

add(68401339, 'center_bar_ticks', "years=[1901,1911,1921,1931,1941,1951,1961,1971,1981,1991,2001,2011]; population=[237.4,238.4,252.09,251.31,278.98,318.66,361.09,439.23,548.16,683.33,846.42,1028.74]; x=np.arange(len(years)); width=.35; fig,ax=plt.subplots(); pps=ax.bar(x-width/2,population,width); ax.set_xticks(x,years)",
    "fig,ax=plt.subplots(); ax.bar(x,population,width); ax.set_xticks(x,years)",
    "fig,ax=plt.subplots(); ax.bar(x-width/2,population,width); ax.set_xticks(x,years)",
    'Year tick positions coincide with centers of the twelve corresponding bars.')

add(68881200, 'offset_text', "data=[1e6+i for i in range(10)]; fig,(ax1,ax2)=plt.subplots(1,2); ax1.plot(data); ax2.plot(data); ax=ax2; fig.canvas.draw(); t=ax2.yaxis.offsetText",
    "ax2.yaxis.offsetText.set_visible(False); ax2.text(0,1.02,'1,000,000',transform=ax2.transAxes)",
    "t.set_text('1,000,000')",
    'After canvas redraw a visible custom 1,000,000 label remains and the original offset text is suppressed on the updated Axes.')

add(68933943, 'proportional_colorbar', "x=np.arange(-2,3,.1); y=x.copy(); X,Y=np.meshgrid(x,y); Z=(np.exp(-X**2-Y**2)-np.exp(-(X-1)**2-(Y-1)**2))*2; levels=np.array([-2,-1,0,1,1.1,2]); fig,ax=plt.subplots(); c=ax.contourf(X,Y,Z,levels=levels)",
    "cbar=plt.colorbar(c,spacing='proportional')",
    "cbar=plt.colorbar(c,spacing='uniform')",
    'Colorbar distances for intervals 1..1.1 and 0..1 have ratio .1 in display coordinates.',
    'The Gaussian grid is coarsened from .025 to .1 only in the fixture; the same levels are retained.')

add(70330575, 'hist2d_vectors', "df1=pd.DataFrame(np.arange(80).reshape(8,10)); x=df1.iloc[[2]]; y=df1.iloc[[3]]; fig,ax=plt.subplots()",
    "x=df1.iloc[2]; y=df1.iloc[3]; plt.hist2d(x,y,bins=(5,5))",
    "x=df1.iloc[[2]]; y=df1.iloc[[3]]",
    'hist2d receives equal-length one-dimensional arrays and produces nonempty frequency bins; either explicitly described row or column extraction is accepted.',
    'Excel input is a fixed 8x10 table. If an answer only defines x/y, the fixture invokes hist2d once afterward.')

add(71236455, 'hist_bin_colors', "df=pd.DataFrame({'Favorite B':['McDonalds','BurgerKing','KFC','Brand4'],'Q1':[5,6,3,2]}); x=df.Q1; i='Q1'; fig,ax=plt.subplots(); result=ax.hist(x,bins=7,color='c'); n,bins,patches=result",
    "for c,p in zip(plt.cm.viridis(np.linspace(0,1,7)),patches): p.set_facecolor(c)",
    "for p in patches: p.set_facecolor('c')",
    'Every histogram bin in one histogram container has a distinct facecolor, including empty bins.')

add(71409131, 'heatmap_boundaries', "my_colors=['#02ab2e','gold','orange','red','darkred']; STEdata=pd.DataFrame(np.tile(np.linspace(0,1,13),(21,1))); ste_order_reg=pd.Series(np.arange(21)); fig,ax=plt.subplots(); data=np.array([[0,.0005,.1,.3,.6,.9]])",
    "norm=matplotlib.colors.BoundaryNorm([0,.001,.25,.5,.75,1],5); sns.heatmap(data,ax=ax,cmap=matplotlib.colors.ListedColormap(my_colors),norm=norm,cbar_kws={'spacing':'uniform'})",
    "sns.heatmap(data,ax=ax,cmap=my_colors)",
    'The five requested intervals map to green/yellow/orange/red/darkred, with equal-sized displayed colorbar blocks.',
    'Question states .001; accepted answer uses .0001. The oracle follows the question, and the control corrects that discrepancy.')

add(71666155, 'individual_bar_colors', "label_list=['one','two','three','four','five','six','seven','eight']; int_list=[302,11,73,10,68,36,42,30]; combi_df=pd.DataFrame({'Labels':label_list,'Number':int_list}); c=['#1b9e77','#a9f971','#fdaa48','#6890F0','#A890F0','#fdaa48','#6890F0','#A890F0']; fig,ax=plt.subplots()",
    "ax.bar(label_list,int_list,color=c)",
    "combi_df[['Number']].plot.bar(color=c,ax=ax)",
    'Eight nonzero bars display the original magnitudes and at least five distinct colors from the supplied list; sorting/pivoting may change category order.')

add(72021021, 'binary_colorbar', "yellow=(249/255,231/255,85/255); blue=(62/255,11/255,81/255); color_list=[yellow,blue]; cmap=matplotlib.colors.ListedColormap(color_list); binary_preds=np.vstack([np.zeros((7,5)),np.ones((4,5))])",
    "norm=matplotlib.colors.BoundaryNorm([0,7/11,1],2); ax=sns.heatmap(binary_preds,cmap=cmap,norm=norm,cbar_kws={'spacing':'proportional'})",
    "ax=sns.heatmap(binary_preds,cmap=cmap)",
    'The colorbar devotes 7/11 of its physical length to class0 and 4/11 to class1 while preserving binary heatmap colors.',
    'The control uses the 7/11 split stated in the question, not the illustrative .67 value in the accepted answer.')

add(72897248, 'mid_step', "y=[-19,-3,4,7,-8,-2,9,15,4,7,1,-14,-4,-4,11,6,-15,-13,2,1]; x=np.arange(len(y))",
    "plt.step(x,y,where='mid')",
    "plt.step(x,y,where='post')",
    'Transitions between adjacent sample levels occur at x midpoints rather than at sample coordinates.')

add(77201787, 'scatter_alpha', "rng=np.random.default_rng(111); df=pd.DataFrame(rng.integers(0,1000,size=(5,5))); ox=np.arange(5); x=np.tile(ox[:,None],(1,5)); y=np.tile(ox,(5,1))",
    "xx,yy=np.meshgrid(range(5),range(5)); values=df.to_numpy()[::-1]; plt.scatter(xx,yy,s=values,color='tab:orange',alpha=values/values.max())",
    "plt.scatter(x,y,s=df.values,color='tab:orange')",
    'Scatter orientation matches the DataFrame (first row on top), sizes correspond to cell values, and alpha is proportional to those values.')

add(77381775, 'trillion_axis', "df=pd.DataFrame({'record_date':pd.date_range('2023-01-01',periods=4),'debt_held_public_amt':[20e12,21e12,22e12,23e12]}); rows=df.copy(); fig,ax=plt.subplots(); ax.plot(rows.record_date,rows.debt_held_public_amt)",
    "ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y,pos:f'${y/1e12:.0f} T'))",
    "ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y,pos:f'${y/1e9:.0f} T'))",
    'Displayed y values are dollars in trillions, via scaling or formatter, with dollar and trillion units indicated.',
    'Treasury network data is replaced by a fixed dated DataFrame, also supplied through a local requests fixture for copied input setup.')

add(77877444, 'shared_colorbar', "df1=pd.DataFrame(np.arange(25).reshape(5,5),columns=list('ABCDE')); df2=pd.DataFrame(np.arange(25,50).reshape(5,5),columns=list('FGHIJ'))",
    "f,axs=plt.subplots(1,2,figsize=(5,5)); sns.heatmap(df1,square=True,vmin=0,vmax=50,cbar=False,ax=axs[0]); sns.heatmap(df2,square=True,vmin=0,vmax=50,cbar=False,ax=axs[1]); cb=f.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,50),cmap='viridis'),ax=axs,orientation='horizontal',shrink=.5); cb.set_label('Scale',loc='right')",
    "f,axs=plt.subplots(1,2,figsize=(5,5)); sns.heatmap(df1,square=True,vmin=0,vmax=50,cbar=True,cbar_kws={'orientation':'horizontal','shrink':.5},ax=axs[0]); sns.heatmap(df2,square=True,vmin=0,vmax=50,cbar=False,ax=axs[1])",
    'Two square heatmaps share a single horizontal colorbar, have aligned bounding boxes, and the colorbar label is right aligned.')

CASES[70330575]['negative_execution_pass'] = False

assert len(CASES) == 50
