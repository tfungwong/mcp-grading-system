"""
tab_dashboard.py – Tab 3: Exam Results Dashboard.
Call render_tab_dashboard() inside `with tab3:`.
"""
import pandas as pd
import streamlit as st


def render_tab_dashboard() -> None:
    """Render the 'Exam Results Dashboard' tab."""
    st.header("📊 Exam Results Dashboard")
    st.markdown("Comprehensive visualization and analysis of grading results")
    st.markdown("---")

    if not st.session_state.get('grading_results'):
        st.info(
            "📁 No grading results available. "
            "Please grade student answers in the '🎓 Grade Student Answers' tab first."
        )
        return

    all_results_full = st.session_state.grading_results

    # ── Exam summary cards ────────────────────────────────────────────
    import statistics as _stats
    from collections import defaultdict

    st.markdown(
        """
        <style>
        .db-exam-card {
            border-radius: 10px; padding: 14px 16px 12px;
            font-family: sans-serif; cursor: pointer;
            transition: border-color .15s;
        }
        .db-exam-card.active  { border: 2px solid #667eea; background: rgba(102,126,234,.12); }
        .db-exam-card.inactive{ border: 2px solid #333;    background: #1e1e2e; }
        .db-ec-name  { font-size: .78em; color: #aaa; margin-bottom: 4px; }
        .db-ec-score { font-size: 1.45em; font-weight: 700; color: #90caf9; }
        .db-ec-row   { display: flex; gap: 12px; margin-top: 6px; flex-wrap: wrap; }
        .db-ec-pill  { font-size: .72em; padding: 2px 9px; border-radius: 999px; }
        .pill-pass   { background: #1b5e20; color: #a5d6a7; }
        .pill-stu    { background: #1a237e; color: #90caf9; }
        .pill-avg    { background: #311b92; color: #ce93d8; }
        </style>
        """,
        unsafe_allow_html=True
    )

    # Build per-exam stats
    _exam_groups: dict = defaultdict(list)
    for _r in all_results_full:
        _eid = _r.get('exam_id') or '(No Exam ID)'
        _exam_groups[_eid].append(_r)

    _all_exam_ids = sorted(_exam_groups.keys())

    # Session state for selected exam
    if 'dashboard_exam_filter' not in st.session_state:
        st.session_state.dashboard_exam_filter = '__ALL__'

    CARD_COLS = 4
    # "All" card + one per exam
    _card_items = [('__ALL__', None)] + [(_eid, _exam_groups[_eid]) for _eid in _all_exam_ids]

    for _row_start in range(0, len(_card_items), CARD_COLS):
        _row = _card_items[_row_start: _row_start + CARD_COLS]
        _cols = st.columns(len(_row))
        for _ci, (_eid, _grp) in enumerate(_row):
            _active = st.session_state.dashboard_exam_filter == _eid
            _cls    = 'active' if _active else 'inactive'
            with _cols[_ci]:
                if _eid == '__ALL__':
                    _n  = len(all_results_full)
                    _ss = [r.get('total_score', 0) or 0 for r in all_results_full]
                    _ms = [r.get('total_max_marks', 1) or 1 for r in all_results_full]
                    _ps = [s / m * 100 for s, m in zip(_ss, _ms)]
                    _avg_pct = sum(_ps) / len(_ps) if _ps else 0
                    _pass_n  = sum(1 for p in _ps if p >= 50)
                    st.markdown(
                        f'<div class="db-exam-card {_cls}">'
                        f'<div class="db-ec-name">📋 All Exams</div>'
                        f'<div class="db-ec-score">{_n} students</div>'
                        f'<div class="db-ec-row">'
                        f'<span class="db-ec-pill pill-avg">Avg {_avg_pct:.0f}%</span>'
                        f'<span class="db-ec-pill pill-pass">Pass {_pass_n}/{_n}</span>'
                        f'</div></div>',
                        unsafe_allow_html=True
                    )
                    if st.button('View All', key='db_card___ALL__',
                                 use_container_width=True,
                                 type='primary' if _active else 'secondary'):
                        st.session_state.dashboard_exam_filter = '__ALL__'
                        st.rerun()
                else:
                    _n  = len(_grp)
                    _ss = [r.get('total_score', 0) or 0 for r in _grp]
                    _ms = [r.get('total_max_marks', 1) or 1 for r in _grp]
                    _ps = [s / m * 100 for s, m in zip(_ss, _ms)]
                    _avg_pct = sum(_ps) / len(_ps) if _ps else 0
                    _pass_n  = sum(1 for p in _ps if p >= 50)
                    st.markdown(
                        f'<div class="db-exam-card {_cls}">'
                        f'<div class="db-ec-name">📋 {_eid}</div>'
                        f'<div class="db-ec-score">{_avg_pct:.0f}%</div>'
                        f'<div class="db-ec-row">'
                        f'<span class="db-ec-pill pill-stu">{_n} students</span>'
                        f'<span class="db-ec-pill pill-pass">Pass {_pass_n}/{_n}</span>'
                        f'</div></div>',
                        unsafe_allow_html=True
                    )
                    if st.button(_eid, key=f'db_card_{_eid}',
                                 use_container_width=True,
                                 type='primary' if _active else 'secondary'):
                        st.session_state.dashboard_exam_filter = _eid
                        st.rerun()

    st.divider()

    # ── Filter results based on selected exam card ────────────────────
    _sel_exam = st.session_state.dashboard_exam_filter
    if _sel_exam == '__ALL__':
        all_results = all_results_full
    else:
        all_results = _exam_groups.get(_sel_exam, [])

    if not all_results:
        st.info(f"No results for exam: {_sel_exam}")
        return

    student_names = [res.get('filename', f'Student {i+1}') for i, res in enumerate(all_results)]

    # ── Pre-compute core numbers ─────────────────────────────────────

    _scores = [r.get('total_score', 0) or 0 for r in all_results]
    _maxs   = [r.get('total_max_marks', 1) or 1 for r in all_results]
    _pcts   = [s / m * 100 for s, m in zip(_scores, _maxs)]
    _names  = [r.get('filename', f'S{i+1}') for i, r in enumerate(all_results)]
    _pass_n = sum(1 for p in _pcts if p >= 50)
    _fail_n = len(_pcts) - _pass_n

    avg_score = _stats.mean(_scores)
    avg_max   = _stats.mean(_maxs)
    avg_pct   = avg_score / (avg_max or 1) * 100
    std_pct   = _stats.stdev(_pcts) if len(_pcts) > 1 else 0.0
    med_pct   = _stats.median(_pcts)
    highest   = max(_scores)
    lowest    = min(_scores)
    max_possible = all_results[0].get('total_max_marks', 0) if all_results else 0

    # ── Overall statistics ────────────────────────────────────────────
    st.subheader("📈 Overall Statistics")
    st.markdown("")

    # Row 1: 3 primary metrics
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        st.metric("Total Students", f"{len(all_results)}")
    with r1c2:
        st.metric("Average Score", f"{avg_score:.1f} / {avg_max:.0f}", f"{avg_pct:.1f}%")
    with r1c3:
        pass_rate_pct = _pass_n / len(_pcts) * 100
        st.metric("Pass Rate (≥50%)", f"{_pass_n} / {len(_pcts)}", f"{pass_rate_pct:.1f}%")

    # Row 2: 4 secondary metrics
    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    with r2c1:
        st.metric("Highest", f"{highest:.1f} / {max_possible:.0f}")
    with r2c2:
        st.metric("Lowest", f"{lowest:.1f} / {max_possible:.0f}")
    with r2c3:
        st.metric("Median Score Rate", f"{med_pct:.1f}%")
    with r2c4:
        st.metric("Std Deviation", f"{std_pct:.2f}%",
                  help="Standard deviation of score rates across all students")

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()

    # ── Quick charts ──────────────────────────────────────────────────
    import plotly.graph_objects as go
    import plotly.express as px

    qc1, qc2 = st.columns(2)

    with qc1:
        st.markdown("##### 🥧 Pass / Fail Distribution")
        _pie = go.Figure(go.Pie(
            labels=['Pass (≥50%)', 'Fail (<50%)'],
            values=[_pass_n, _fail_n],
            hole=0.45,
            marker=dict(colors=['#4caf50', '#f44336']),
            textinfo='label+percent+value',
            hovertemplate='%{label}: %{value} students (%{percent})<extra></extra>'
        ))
        _pie.update_layout(
            height=340, margin=dict(l=20, r=20, t=30, b=20),
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            legend=dict(orientation='h', y=-0.1),
            annotations=[dict(text=f'{len(_pcts)}<br>Total', x=0.5, y=0.5,
                               font_size=16, showarrow=False, font_color='#ccc')]
        )
        st.plotly_chart(_pie, use_container_width=True)

    with qc2:
        st.markdown("##### 📈 Score Rate per Student")
        _sorted = sorted(zip(_pcts, _names), key=lambda x: x[0])
        _sp, _sn = zip(*_sorted) if _sorted else ([], [])
        _line = go.Figure()
        _line.add_trace(go.Scatter(
            x=list(_sn), y=list(_sp),
            mode='lines+markers',
            line=dict(color='#667eea', width=2),
            marker=dict(size=8, color=list(_sp),
                        colorscale=[[0,'#f44336'],[0.5,'#ffeb3b'],[1,'#4caf50']],
                        cmin=0, cmax=100, showscale=False),
            hovertemplate='%{x}<br>Score Rate: %{y:.1f}%<extra></extra>'
        ))
        _line.add_hline(y=50, line_dash='dash', line_color='#888',
                        annotation_text='Pass line (50%)',
                        annotation_position='bottom right')
        _line.update_layout(
            height=340, margin=dict(l=40, r=20, t=30, b=60),
            xaxis=dict(title='Student', tickangle=-30, tickfont=dict(size=10)),
            yaxis=dict(title='Score Rate (%)', range=[0, 105]),
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            hovermode='x unified'
        )
        st.plotly_chart(_line, use_container_width=True)

    st.divider()

    # ── Per-question average ──────────────────────────────────────────
    st.markdown("##### 📉 Average Score Rate per Question (All Students)")
    _q_map: dict = {}
    for _r in all_results:
        for _qi in _r.get('results', []):
            _qn = str(_qi.get('question_number', '?'))
            _sc = _qi.get('score', 0) or 0
            _mx = _qi.get('max_marks', 1) or 1
            _q_map.setdefault(_qn, []).append(_sc / _mx * 100)

    if _q_map:
        _q_labels = sorted(_q_map.keys(), key=lambda x: (len(x), x))
        _q_avgs   = [sum(_q_map[k]) / len(_q_map[k]) for k in _q_labels]
        _q_stds   = [
            _stats.stdev(_q_map[k]) if len(_q_map[k]) > 1 else 0.0
            for k in _q_labels
        ]
        _q_fig = go.Figure()
        # Shaded ±1 SD band
        _q_fig.add_trace(go.Scatter(
            x=_q_labels + _q_labels[::-1],
            y=[a + s for a, s in zip(_q_avgs, _q_stds)] +
              [a - s for a, s in zip(_q_avgs[::-1], _q_stds[::-1])],
            fill='toself', fillcolor='rgba(102,126,234,0.15)',
            line=dict(color='rgba(0,0,0,0)'),
            name='±1 SD', hoverinfo='skip', showlegend=True
        ))
        _q_fig.add_trace(go.Scatter(
            x=_q_labels, y=_q_avgs,
            mode='lines+markers',
            name='Avg Rate',
            line=dict(color='#667eea', width=2),
            marker=dict(size=9, color=_q_avgs,
                        colorscale=[[0,'#f44336'],[0.5,'#ffeb3b'],[1,'#4caf50']],
                        cmin=0, cmax=100, showscale=True,
                        colorbar=dict(title='%', thickness=12, len=0.75)),
            error_y=dict(type='data', array=_q_stds, visible=True,
                         color='rgba(150,150,150,0.6)', thickness=1.5, width=5),
            customdata=list(zip(_q_stds, [len(_q_map[k]) for k in _q_labels])),
            hovertemplate=(
                'Q%{x}<br>Avg: %{y:.1f}%<br>'
                'SD: %{customdata[0]:.1f}%<br>n=%{customdata[1]}<extra></extra>'
            )
        ))
        _q_fig.add_hline(y=50, line_dash='dot', line_color='#888',
                         annotation_text='50%', annotation_position='right')
        _q_fig.update_layout(
            height=340, margin=dict(l=40, r=80, t=20, b=40),
            xaxis=dict(title='Question'),
            yaxis=dict(title='Avg Score Rate (%)', range=[0, 115]),
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            hovermode='x unified',
            legend=dict(orientation='h', y=1.08)
        )
        st.plotly_chart(_q_fig, use_container_width=True)
    else:
        st.info("No per-question data available.")

    st.divider()

    # ── Detailed analysis tabs ────────────────────────────────────────
    st.subheader("📊 Detailed Analysis")
    st.markdown("")

    vis_tab1, vis_tab2, vis_tab3 = st.tabs(
        ["Student Scores", "Question Analysis", "Grade Distribution"]
    )

    with vis_tab1:
        st.markdown("#### Student Score Comparison")
        st.caption("Compare scores across all students with interactive visualization")
        st.markdown("")

        chart_data = []
        for res in all_results:
            chart_data.append({
                'Student':    res.get('filename', 'Unknown')[:30],
                'Score':      res.get('total_score', 0),
                'Max Score':  res.get('total_max_marks', 0),
                'Score Rate': (
                    res.get('total_score', 0) / res.get('total_max_marks', 1) * 100
                    if res.get('total_max_marks', 0) > 0 else 0
                ),
            })

        df_students = pd.DataFrame(chart_data)

        try:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name='Score',
                x=df_students['Student'], y=df_students['Score'],
                marker_color='rgb(102, 126, 234)',
                marker_line_color='rgb(102, 126, 234)',
                marker_line_width=1.5
            ))
            fig.add_trace(go.Bar(
                name='Max Score',
                x=df_students['Student'], y=df_students['Max Score'],
                marker_color='rgba(118, 75, 162, 0.3)',
                marker_line_color='rgb(118, 75, 162)',
                marker_line_width=1
            ))
            fig.update_layout(
                title={'text': 'Student Score Comparison', 'x': 0.5, 'xanchor': 'center'},
                xaxis_title='Student', yaxis_title='Score',
                barmode='overlay', height=550, hovermode='x unified',
                plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                font=dict(size=12), margin=dict(l=60, r=40, t=80, b=80)
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            st.bar_chart(df_students.set_index('Student')[['Score', 'Max Score']])

        with st.expander("View Detailed Data"):
            st.dataframe(
                df_students.style.format({
                    'Score': '{:.1f}', 'Max Score': '{:.0f}', 'Score Rate': '{:.1f}%'
                }),
                use_container_width=True
            )

    with vis_tab2:
        st.markdown("#### Question Score Analysis")
        st.caption("Detailed breakdown of each question's performance")
        st.markdown("")

        col_select, _ = st.columns([2, 3])
        with col_select:
            selected_idx = st.selectbox(
                "Select Student",
                range(len(student_names)),
                format_func=lambda x: student_names[x]
            )

        if selected_idx is not None:
            selected_result = all_results[selected_idx]
            results_data = selected_result.get('results', [])

            if results_data:
                question_data = []
                for item in results_data:
                    question_data.append({
                        'Question':   item.get('question_number', 'N/A'),
                        'Score':      item.get('score', 0),
                        'Max Score':  item.get('max_marks', 0),
                        'Score Rate': (
                            item.get('score', 0) / item.get('max_marks', 1) * 100
                            if item.get('max_marks', 0) > 0 else 0
                        ),
                        'Status':     item.get('status', 'N/A'),
                    })

                df_questions = pd.DataFrame(question_data)

                try:
                    colors = [
                        'rgb(76, 175, 80)' if rate >= 80 else
                        'rgb(255, 193, 7)'  if rate >= 60 else
                        'rgb(244, 67, 54)'
                        for rate in df_questions['Score Rate']
                    ]
                    fig2 = go.Figure()
                    fig2.add_trace(go.Bar(
                        x=df_questions['Question'], y=df_questions['Score'],
                        name='Score', marker_color=colors,
                        marker_line_color='rgba(0,0,0,0.2)', marker_line_width=1,
                        text=df_questions['Score Rate'].apply(lambda x: f'{x:.1f}%'),
                        textposition='outside'
                    ))
                    fig2.add_trace(go.Scatter(
                        x=df_questions['Question'], y=df_questions['Max Score'],
                        name='Max Score', mode='lines+markers',
                        line=dict(color='rgb(118, 75, 162)', dash='dash', width=2),
                        marker=dict(size=10, color='rgb(118, 75, 162)')
                    ))
                    fig2.update_layout(
                        title={'text': f'{student_names[selected_idx]} - Question Scores',
                               'x': 0.5, 'xanchor': 'center'},
                        xaxis_title='Question', yaxis_title='Score',
                        height=550, showlegend=True, hovermode='x unified',
                        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(size=12), margin=dict(l=60, r=40, t=80, b=80)
                    )
                    st.plotly_chart(fig2, use_container_width=True)
                except ImportError:
                    st.bar_chart(df_questions.set_index('Question')['Score'])

                with st.expander("View Question Details"):
                    st.dataframe(
                        df_questions.style.format({
                            'Score': '{:.1f}', 'Max Score': '{:.0f}', 'Score Rate': '{:.1f}%'
                        }).background_gradient(
                            subset=['Score Rate'], cmap='RdYlGn', vmin=0, vmax=100
                        ),
                        use_container_width=True
                    )
            else:
                st.warning("No detailed question data available for this student")

    with vis_tab3:
        st.markdown("#### Grade Distribution Analysis")
        st.caption("Statistical overview of score patterns and grade distribution")
        st.markdown("")

        all_scores      = [r.get('total_score', 0) for r in all_results]
        all_max_marks   = [r.get('total_max_marks', 1) for r in all_results]
        all_percentages = [
            (s / m * 100) if m > 0 else 0
            for s, m in zip(all_scores, all_max_marks)
        ]

        col_h1, col_h2 = st.columns(2)

        with col_h1:
            st.markdown("##### Score Distribution (Raw Scores)")
            try:
                fig3 = px.histogram(x=all_scores, nbins=10,
                                    labels={'x': 'Score', 'y': 'Count'})
                fig3.update_traces(marker_color='rgb(102, 126, 234)')
                fig3.update_layout(
                    height=400,
                    plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                    margin=dict(l=40, r=20, t=40, b=40)
                )
                st.plotly_chart(fig3, use_container_width=True)
            except ImportError:
                st.bar_chart(pd.Series(all_scores).value_counts().sort_index())

        with col_h2:
            st.markdown("##### Score Distribution (Percentage)")
            try:
                fig4 = px.histogram(x=all_percentages, nbins=10,
                                    labels={'x': 'Score Rate (%)', 'y': 'Count'})
                fig4.update_traces(marker_color='rgb(118, 75, 162)')
                fig4.update_layout(
                    height=400,
                    plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                    margin=dict(l=40, r=20, t=40, b=40)
                )
                st.plotly_chart(fig4, use_container_width=True)
            except ImportError:
                st.bar_chart(pd.Series(all_percentages).value_counts().sort_index())

        st.markdown("")
        st.markdown("##### Grade Distribution")

        def _grade(pct):
            if pct >= 90: return 'A (90-100%)'
            if pct >= 80: return 'B (80-89%)'
            if pct >= 70: return 'C (70-79%)'
            if pct >= 60: return 'D (60-69%)'
            return 'F (<60%)'

        grades       = [_grade(p) for p in all_percentages]
        grade_counts = pd.Series(grades).value_counts().sort_index()

        try:
            colors_g = [
                'rgb(76, 175, 80)', 'rgb(139, 195, 74)',
                'rgb(255, 193, 7)', 'rgb(255, 152, 0)', 'rgb(244, 67, 54)'
            ]
            fig5 = go.Figure(data=[go.Pie(
                labels=grade_counts.index,
                values=grade_counts.values,
                marker=dict(colors=colors_g[:len(grade_counts)]),
                hole=.3
            )])
            fig5.update_layout(
                title={'text': 'Grade Distribution', 'x': 0.5, 'xanchor': 'center'},
                height=450,
                plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                font=dict(size=12)
            )
            st.plotly_chart(fig5, use_container_width=True)
        except ImportError:
            st.bar_chart(pd.DataFrame({'Count': grade_counts}))

        # ── Statistical Summary (always visible) ───────────────────────
        st.markdown("##### 📐 Statistical Summary")
        s = pd.Series(all_percentages)
        ss1, ss2, ss3, ss4 = st.columns(4)
        with ss1:
            st.metric("Mean",   f"{s.mean():.1f}%")
            st.metric("Median", f"{s.median():.1f}%")
        with ss2:
            st.metric("Std Dev",  f"{s.std():.2f}%")
            st.metric("Variance", f"{s.var():.2f}")
        with ss3:
            st.metric("Q1 (25th pct)", f"{s.quantile(0.25):.1f}%")
            st.metric("Q3 (75th pct)", f"{s.quantile(0.75):.1f}%")
        with ss4:
            _pass60  = sum(1 for p in all_percentages if p >= 60) / len(all_percentages) * 100
            _excel90 = sum(1 for p in all_percentages if p >= 90) / len(all_percentages) * 100
            st.metric("Pass Rate (≥60%)",      f"{_pass60:.1f}%")
            st.metric("Excellence Rate (≥90%)", f"{_excel90:.1f}%")
