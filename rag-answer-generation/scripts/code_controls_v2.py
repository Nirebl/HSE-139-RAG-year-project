from code_benchmark_cases import CASES


def controls():
    result = []
    for qid, case in CASES.items():
        for label in ['positive', 'negative']:
            code = case[label]
            if case['name'] == 'line_styles' and label == 'positive':
                code = "for col,style in zip(new_df_brindabella.columns[:7],linestyles):\n ax.plot(new_df_brindabella.index,new_df_brindabella[col],linestyle=style,label=col)"
            if case['name'] == 'shared_colorbar' and label == 'positive':
                code = code.replace('square=True,', "square=True,cmap='viridis',")
            result.append(dict(control_id=f'{qid}:{label}', question_number=qid, case=case['name'], method=label,
                               code=code, expected_task_pass=label == 'positive',
                               expected_execution_pass=case.get('negative_execution_pass', True) if label == 'negative' else True))
    by_name = {c['name']: q for q, c in CASES.items()}
    positives = {r['case']: r['code'] for r in result if r['method'] == 'positive'}
    def add(name, label, code, passed):
        result.append(dict(control_id=f'{by_name[name]}:{label}', question_number=by_name[name], case=name,
                           method=label, code=code, expected_task_pass=passed, expected_execution_pass=True))
    add('line_styles', 'substituted_data', CASES[by_name['line_styles']]['positive'], False)
    add('line_styles', 'alternative_cycle', "ax.set_prop_cycle(plt.cycler(linestyle=linestyles)); new_df_brindabella.iloc[:,:7].plot(ax=ax)", True)
    add('line_styles', 'changed_values', "new_df_brindabella.iloc[:,0] += 100\n" + positives['line_styles'], False)
    add('rank_segments', 'float_line_alternative', "def energy_rank(data,marker_width=.5,color='blue'):\n x=np.repeat(np.arange(1,len(data)+1),2).astype(float); x[::2]-=.25; x[1::2]+=.25\n return [plt.Line2D(x,np.repeat(data,2))]", True)
    add('rank_segments', 'shifted_ranks', positives['rank_segments'].replace('x=np.arange', 'data=np.asarray(data)+10; x=np.arange'), False)
    add('step_interpolation', 'manual_steps', "ax=plt.gca(); ax.add_collection(LineCollection([[(0,1),(1,1)],[(1,1),(1,2)],[(1,2),(2,2)]])); ax.autoscale()", True)
    add('mid_step', 'explicit_vertices', "edges=np.r_[x[0],(x[:-1]+x[1:])/2,x[-1]]; plt.plot(np.repeat(edges,2)[1:-1],np.repeat(y,2))", True)
    add('mid_step', 'wrong_drawstyle_label', "plt.step([0,0],[1,2],where='mid')", False)
    add('mid_step', 'unsorted_samples', "x=np.asarray(x)[::-1]; plt.step(x,y,where='mid')", False)
    add('vline_data_units', 'plot_data_line', "ax1.plot([x,x],[.25,.5])", True)
    add('vline_data_units', 'converted_axes_fractions', "ax1.axvline(x,ymin=.625,ymax=.75)", False)
    add('scientific_labels', 'swapped_annotations', "p.bar_label(p.containers[0],labels=[f'{v:.2E}' for v in df.proportianPositive[::-1]])", False)
    add('scientific_labels', 'wrong_bar_values', "for bar in p.containers[0]: bar.set_height(100)\n" + positives['scientific_labels'], False)
    add('scientific_labels', 'text_labels', "for bar,value in zip(p.containers[0],df.proportianPositive): ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{value:.2e}',ha='center')", True)
    add('center_bar_ticks', 'substituted_heights', positives['center_bar_ticks'].replace('ax.bar(x,population,width)', 'ax.bar(x,np.ones(12),width)'), False)
    add('scatter_names', 'substituted_players', "df=pd.DataFrame({'Player':['X','Y','Z'],'Saves':[1,2,3],'SoTA':[4,5,6]}); fig,ax=plt.subplots(); ax.scatter(df.Saves,df.SoTA)\n" + positives['scatter_names'], False)
    add('scatter_names', 'labels_without_points', "fig,ax=plt.subplots()\n" + positives['scatter_names'], False)
    add('tenor_spacing', 'wrong_yields', "data['yield'] += 10\n" + positives['tenor_spacing'], False)
    add('tenor_spacing', 'wrong_tick_mapping', positives['tenor_spacing'].replace('ax.set_xticks(data.Month,data.tenor)', 'ax.set_xticks(data.Month,list(data.tenor)[::-1])'), False)
    add('hist2d_vectors', 'column_vectors', 'plt.hist2d(df1.iloc[:,2],df1.iloc[:,3],bins=(5,5))', True)
    add('hist2d_vectors', 'unrelated_observations', 'plt.hist2d(np.arange(10),np.arange(10),bins=(5,5))', False)
    add('individual_bar_colors', 'permuted_colors', 'ax.bar(label_list,int_list,color=c[::-1])', True)
    add('individual_bar_colors', 'horizontal_alternative', 'ax.barh(label_list,int_list,color=c)', True)
    add('individual_bar_colors', 'indexed_ticks_with_legend', "combi_df.Number.plot.bar(color=c,ax=ax); ax.legend(ax.patches,combi_df.Labels)", True)
    add('individual_bar_colors', 'pivoted_columns', "combi_df.pivot(columns='Labels',values='Number').plot.bar(color=c,stacked=True,ax=ax)", True)
    add('individual_bar_colors', 'unrequested_palette', "ax.bar(label_list,int_list,color=['red','green','blue','cyan','magenta','yellow','white','black'])", False)
    add('shared_colorbar', 'unrelated_colorbar_palette', CASES[by_name['shared_colorbar']]['positive'], False)
    add('shared_colorbar', 'not_half_width', positives['shared_colorbar'].replace('shrink=.5','shrink=1'), False)
    add('shared_colorbar', 'different_normalization', positives['shared_colorbar'].replace('sns.heatmap(df2,square=True,cmap=\'viridis\',vmin=0,vmax=50', 'sns.heatmap(df2,square=True,cmap=\'viridis\',vmin=0,vmax=100'), False)
    add('symbolic_point', 'wrong_domain', "plot(f,(x,0,5),markers=[{'args':[2,-1],'marker':'s'}])", False)
    return result
