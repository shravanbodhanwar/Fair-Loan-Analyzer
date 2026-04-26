/* FairLoan Analyzer — Main Application Logic */

const API = '';
let state = { datasetId: null, datasetInfo: null, auditResult: null, mitigationResult: null, selectedStrategy: null };

// ---- Navigation ----
function navigateTo(page) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
    document.getElementById('page-' + page).classList.add('active');
    const navLink = document.querySelector(`[data-page="${page}"]`);
    if (navLink) navLink.classList.add('active');
    updatePipelineSteps(page);
    if (page === 'audit' && state.datasetInfo) populateAuditConfig();
    if (page === 'mitigation' && state.auditResult) loadRecommendation();
    if (page === 'report') renderReport();
    window.scrollTo(0, 0);
}

function updatePipelineSteps(page) {
    const steps = ['upload', 'audit', 'mitigation', 'report'];
    const idx = steps.indexOf(page);
    steps.forEach((s, i) => {
        const el = document.getElementById('step-' + s);
        el.className = 'pipeline-step';
        if (i < idx || (s === 'upload' && state.datasetId)) el.classList.add('completed');
        if (s === page) el.classList.add('active');
    });
}

// ---- Nav click handlers ----
document.querySelectorAll('.nav-link').forEach(link => {
    link.addEventListener('click', e => { e.preventDefault(); navigateTo(link.dataset.page); });
});

// ---- File Upload ----
const uploadZone = document.getElementById('upload-zone');
const fileInput = document.getElementById('file-input');

uploadZone.addEventListener('click', () => fileInput.click());
uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', e => {
    e.preventDefault(); uploadZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => { if (fileInput.files.length) uploadFile(fileInput.files[0]); });

async function uploadFile(file) {
    const form = new FormData();
    form.append('file', file);
    uploadZone.innerHTML = '<div class="loading-spinner"></div><p>Uploading...</p>';
    try {
        const res = await fetch(API + '/api/upload', { method: 'POST', body: form });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Upload failed');
        state.datasetId = data.id;
        state.datasetInfo = data;
        showDatasetInfo(data);
        loadPreview(data.id);
        loadEDA(data.id);
    } catch (err) {
        uploadZone.innerHTML = `<p style="color:var(--danger)">Error: ${err.message}</p>`;
    }
}

async function loadDemoDataset() {
    document.getElementById('btn-load-demo').disabled = true;
    document.getElementById('btn-load-demo').textContent = '⏳ Loading...';
    try {
        const res = await fetch(API + '/api/datasets');
        const datasets = await res.json();
        if (datasets.length === 0) throw new Error('No demo dataset available');
        const demo = datasets[0];
        state.datasetId = demo.id;
        state.datasetInfo = demo;
        showDatasetInfo(demo);
        loadPreview(demo.id);
        loadEDA(demo.id);
    } catch (err) {
        alert('Error loading demo: ' + err.message);
    } finally {
        const btn = document.getElementById('btn-load-demo');
        btn.disabled = false;
        btn.innerHTML = '<span>📁</span> Use Demo Dataset (Adult Census Income)';
    }
}

function showDatasetInfo(info) {
    const el = document.getElementById('dataset-info');
    el.classList.remove('hidden');
    document.getElementById('info-grid').innerHTML = `
        <div class="info-item"><div class="info-value">${info.rows.toLocaleString()}</div><div class="info-label">Rows</div></div>
        <div class="info-item"><div class="info-value">${info.columns}</div><div class="info-label">Columns</div></div>
        <div class="info-item"><div class="info-value">${info.protected_attributes.length}</div><div class="info-label">Protected Attrs</div></div>
        <div class="info-item"><div class="info-value">${Object.values(info.column_types).filter(t=>t==='categorical').length}</div><div class="info-label">Categorical</div></div>
    `;
    document.getElementById('protected-attrs').innerHTML = info.protected_attributes.length
        ? `<h3>🛡️ Detected Protected Attributes:</h3>${info.protected_attributes.map(a=>`<span class="attr-tag">${a}</span>`).join('')}`
        : '<h3>No protected attributes auto-detected. You can manually select during audit.</h3>';
}

async function loadPreview(id) {
    const res = await fetch(API + `/api/datasets/${id}/preview`);
    const data = await res.json();
    const el = document.getElementById('data-preview');
    el.classList.remove('hidden');
    if (!data.rows.length) return;
    const cols = Object.keys(data.rows[0]);
    const rows = data.rows.slice(0, 20);
    document.getElementById('table-container').innerHTML = `<table>
        <thead><tr>${cols.map(c=>`<th>${c}</th>`).join('')}</tr></thead>
        <tbody>${rows.map(r=>`<tr>${cols.map(c=>`<td>${r[c]}</td>`).join('')}</tr>`).join('')}</tbody>
    </table>`;
}

async function loadEDA(id) {
    const res = await fetch(API + '/api/analysis/eda', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ dataset_id: id })
    });
    const eda = await res.json();
    const section = document.getElementById('eda-section');
    section.classList.remove('hidden');
    const grid = document.getElementById('eda-charts');
    grid.innerHTML = '';
    eda.distributions.forEach(dist => {
        if (dist.values && Object.keys(dist.values).length > 0 && Object.keys(dist.values).length <= 15) {
            const card = document.createElement('div');
            card.className = 'chart-container glass-card';
            card.innerHTML = `<h3>${dist.column} (${dist.dtype})</h3><canvas id="eda-${dist.column.replace(/[^a-z0-9]/gi,'')}"></canvas>`;
            grid.appendChild(card);
            setTimeout(() => {
                const ctx = card.querySelector('canvas').getContext('2d');
                new Chart(ctx, {
                    type: 'bar',
                    data: { labels: Object.keys(dist.values), datasets: [{ label: 'Count', data: Object.values(dist.values),
                        backgroundColor: 'rgba(102,126,234,0.6)', borderColor: '#667eea', borderWidth: 1, borderRadius: 6 }] },
                    options: chartOpts('Count')
                });
            }, 100);
        }
    });
    document.getElementById('upload-actions').classList.remove('hidden');
}

function chartOpts(yLabel) {
    return {
        responsive: true, maintainAspectRatio: true,
        plugins: { legend: { display: false } },
        scales: {
            x: { ticks: { color: '#94a3b8', maxRotation: 45, font: { size: 11 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
            y: { ticks: { color: '#94a3b8', font: { size: 11 } }, grid: { color: 'rgba(255,255,255,0.05)' }, title: { display: true, text: yLabel, color: '#94a3b8' } }
        }
    };
}

// ---- Audit ----
function populateAuditConfig() {
    if (!state.datasetInfo) return;
    const cols = state.datasetInfo.column_names;
    const protAttrs = state.datasetInfo.protected_attributes;
    const targetSel = document.getElementById('select-target');
    const protSel = document.getElementById('select-protected');
    targetSel.innerHTML = cols.map(c => `<option value="${c}" ${c==='income'?'selected':''}>${c}</option>`).join('');
    protSel.innerHTML = cols.map(c => `<option value="${c}" ${c==='sex'?'selected':''}>${c} ${protAttrs.includes(c)?'🛡️':''}</option>`).join('');
    protSel.addEventListener('change', () => loadPrivilegedGroups());
    loadPrivilegedGroups();
}

async function loadPrivilegedGroups() {
    const attr = document.getElementById('select-protected').value;
    const res = await fetch(API + `/api/datasets/${state.datasetId}/preview`);
    const data = await res.json();
    const vals = [...new Set(data.rows.map(r => r[attr]))].sort();
    const sel = document.getElementById('select-privileged');
    sel.innerHTML = vals.map(v => `<option value="${v}" ${String(v).trim().toLowerCase()==='male'?'selected':''}>${v}</option>`).join('');
}

async function runAudit() {
    const target = document.getElementById('select-target').value;
    const protected_attr = document.getElementById('select-protected').value;
    const privileged = document.getElementById('select-privileged').value;
    document.getElementById('audit-loading').classList.remove('hidden');
    document.getElementById('audit-results').classList.add('hidden');
    document.getElementById('btn-run-audit').disabled = true;
    try {
        const res = await fetch(API + '/api/fairness/audit', {
            method: 'POST', headers: {'Content-Type':'application/json'},
            body: JSON.stringify({ dataset_id: state.datasetId, target_variable: target, protected_attribute: protected_attr, privileged_group: privileged })
        });
        const result = await res.json();
        if (!res.ok) throw new Error(result.detail || 'Audit failed');
        state.auditResult = result;
        renderAuditResults(result);
    } catch (err) {
        alert('Audit error: ' + err.message);
    } finally {
        document.getElementById('audit-loading').classList.add('hidden');
        document.getElementById('btn-run-audit').disabled = false;
    }
}

function renderAuditResults(r) {
    document.getElementById('audit-results').classList.remove('hidden');
    // Summary
    const worstSev = Object.values(r.severity).includes('red') ? 'red' : Object.values(r.severity).includes('yellow') ? 'yellow' : 'green';
    document.getElementById('audit-summary-banner').className = `summary-banner glass-card severity-${worstSev}`;
    document.getElementById('audit-summary-banner').innerHTML = `<p>${r.summary}</p><p style="margin-top:0.5rem;color:var(--text-muted)">Overall Model Accuracy: <strong>${(r.overall_accuracy*100).toFixed(1)}%</strong></p>`;

    // Metrics grid
    const metricInfo = {
        disparate_impact: { name: 'Disparate Impact', desc: 'Ratio of positive outcome rates (≥0.8 is fair)', fmt: v => v.toFixed(3) },
        demographic_parity_diff: { name: 'Demographic Parity Diff', desc: 'Difference in selection rates (closer to 0 is fair)', fmt: v => v.toFixed(3) },
        equal_opportunity_diff: { name: 'Equal Opportunity Diff', desc: 'Difference in true positive rates across groups', fmt: v => v.toFixed(3) },
        equalized_odds_diff: { name: 'Equalized Odds Diff', desc: 'Max difference in TPR and FPR across groups', fmt: v => v.toFixed(3) }
    };
    document.getElementById('metrics-grid').innerHTML = Object.entries(metricInfo).map(([key, info]) => `
        <div class="metric-card severity-${r.severity[key]}">
            <div><span class="metric-light ${r.severity[key]}"></span><span class="metric-name">${info.name}</span></div>
            <div class="metric-value">${info.fmt(r[key])}</div>
            <div class="metric-desc">${info.desc}</div>
        </div>
    `).join('');

    // Selection rate chart
    renderSelectionRateChart(r.group_metrics);
    // Group metrics table
    renderGroupTable(r.group_metrics);
}

function renderSelectionRateChart(groups) {
    const canvas = document.getElementById('chart-selection-rates');
    if (canvas._chart) canvas._chart.destroy();
    const colors = groups.map((_, i) => i === 0 ? 'rgba(102,126,234,0.7)' : 'rgba(239,68,68,0.7)');
    const chart = new Chart(canvas.getContext('2d'), {
        type: 'bar',
        data: { labels: groups.map(g => g.group), datasets: [
            { label: 'Selection Rate', data: groups.map(g => (g.selection_rate * 100).toFixed(1)), backgroundColor: colors, borderRadius: 8, barPercentage: 0.6 }
        ]},
        options: { ...chartOpts('Selection Rate (%)'), plugins: { legend: { display: false } } }
    });
    canvas._chart = chart;
}

function renderGroupTable(groups) {
    const el = document.getElementById('group-metrics-table');
    el.innerHTML = `<h3>Per-Group Performance Metrics</h3><div class="table-container"><table>
        <thead><tr><th>Group</th><th>Count</th><th>Selection Rate</th><th>TPR</th><th>FPR</th><th>Precision</th><th>Accuracy</th></tr></thead>
        <tbody>${groups.map(g => `<tr><td><strong>${g.group}</strong></td><td>${g.count}</td>
            <td>${(g.selection_rate*100).toFixed(1)}%</td><td>${(g.tpr*100).toFixed(1)}%</td>
            <td>${(g.fpr*100).toFixed(1)}%</td><td>${(g.precision*100).toFixed(1)}%</td>
            <td>${(g.accuracy*100).toFixed(1)}%</td></tr>`).join('')}</tbody></table></div>`;
}

// ---- Mitigation ----
function selectStrategy(strategy) {
    state.selectedStrategy = strategy;
    document.querySelectorAll('.strategy-card').forEach(c => c.classList.remove('selected'));
    document.querySelector(`[data-strategy="${strategy}"]`).classList.add('selected');
    document.getElementById('btn-apply-mitigation').disabled = false;
}

async function loadRecommendation() {
    try {
        const res = await fetch(API + `/api/mitigation/recommend/${state.datasetId}`);
        const data = await res.json();
        const banner = document.getElementById('recommendation-banner');
        banner.classList.remove('hidden');
        const names = { reweighing: 'Pre-processing: Reweighing', constrained: 'In-processing: Constrained Learning', threshold: 'Post-processing: Threshold Optimizer' };
        banner.innerHTML = `<strong>💡 Recommended Strategy:</strong> ${names[data.recommended_strategy]}<br><small style="color:var(--text-secondary)">Based on your audit results, this strategy is most likely to improve fairness.</small>`;
        selectStrategy(data.recommended_strategy);
    } catch (e) { /* ignore */ }
}

async function applyMitigation() {
    if (!state.selectedStrategy || !state.auditResult) return;
    document.getElementById('mitigation-loading').classList.remove('hidden');
    document.getElementById('comparison-section').classList.add('hidden');
    document.getElementById('btn-apply-mitigation').disabled = true;
    try {
        const res = await fetch(API + '/api/mitigation/apply', {
            method: 'POST', headers: {'Content-Type':'application/json'},
            body: JSON.stringify({
                dataset_id: state.datasetId,
                target_variable: state.auditResult.target_variable,
                protected_attribute: state.auditResult.protected_attribute,
                privileged_group: state.auditResult.privileged_group,
                strategy: state.selectedStrategy
            })
        });
        const result = await res.json();
        if (!res.ok) throw new Error(result.detail || 'Mitigation failed');
        state.mitigationResult = result;
        renderComparison(result);
    } catch (err) {
        alert('Mitigation error: ' + err.message);
    } finally {
        document.getElementById('mitigation-loading').classList.add('hidden');
        document.getElementById('btn-apply-mitigation').disabled = false;
    }
}

function renderComparison(r) {
    document.getElementById('comparison-section').classList.remove('hidden');
    const accChange = (r.accuracy_tradeoff * 100).toFixed(2);
    document.getElementById('comparison-header').innerHTML = `
        <h2>${r.strategy_name}</h2><p style="color:var(--text-secondary)">${r.strategy_description}</p>
        <p style="margin-top:1rem">Accuracy Change: <strong style="color:${r.accuracy_tradeoff >= 0 ? 'var(--success)' : 'var(--warning)'}">${r.accuracy_tradeoff >= 0 ? '+' : ''}${accChange}%</strong></p>
    `;
    const metrics = ['disparate_impact', 'demographic_parity_diff', 'equal_opportunity_diff', 'equalized_odds_diff'];
    const names = { disparate_impact: 'Disparate Impact', demographic_parity_diff: 'Demographic Parity', equal_opportunity_diff: 'Equal Opportunity', equalized_odds_diff: 'Equalized Odds' };
    document.getElementById('comparison-grid').innerHTML = metrics.map(m => {
        const bv = r.before[m], av = r.after[m], imp = r.fairness_improvement[m];
        const improved = m === 'disparate_impact' ? av > bv : Math.abs(av) < Math.abs(bv);
        return `<div class="comparison-card">
            <div class="comp-label">${names[m]}</div>
            <div class="comp-before">${bv.toFixed(3)}</div>
            <div class="comp-after ${improved?'improved':'worsened'}">${av.toFixed(3)}</div>
            <div class="improvement-badge ${imp>=0?'positive':'negative'}">${imp>=0?'↑':'↓'} ${Math.abs(imp).toFixed(3)}</div>
        </div>`;
    }).join('');
    renderTradeoffChart(r);
}

function renderTradeoffChart(r) {
    const canvas = document.getElementById('chart-tradeoff');
    if (canvas._chart) canvas._chart.destroy();
    const chart = new Chart(canvas.getContext('2d'), {
        type: 'bar',
        data: {
            labels: ['Accuracy', 'Disparate Impact', 'Dem. Parity\n(closer to 0)', 'Equal Opp.\n(closer to 0)'],
            datasets: [
                { label: 'Before', data: [r.before.overall_accuracy, r.before.disparate_impact, Math.abs(r.before.demographic_parity_diff), Math.abs(r.before.equal_opportunity_diff)],
                  backgroundColor: 'rgba(239,68,68,0.5)', borderColor: '#ef4444', borderWidth: 1, borderRadius: 6 },
                { label: 'After', data: [r.after.overall_accuracy, r.after.disparate_impact, Math.abs(r.after.demographic_parity_diff), Math.abs(r.after.equal_opportunity_diff)],
                  backgroundColor: 'rgba(16,185,129,0.5)', borderColor: '#10b981', borderWidth: 1, borderRadius: 6 }
            ]
        },
        options: { responsive: true, plugins: { legend: { labels: { color: '#94a3b8' } } },
            scales: { x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                      y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' }, min: 0, max: 1 } } }
    });
    canvas._chart = chart;
}

// ---- Report ----
function renderReport() {
    const info = state.datasetInfo, audit = state.auditResult, mit = state.mitigationResult;
    document.getElementById('report-header').innerHTML = `<h2>⚖️ Fairness Audit Report</h2><p style="color:var(--text-secondary)">Generated: ${new Date().toLocaleString()}</p>`;
    document.getElementById('report-dataset').innerHTML = info ? `<h3>📁 Dataset</h3><p><strong>${info.filename}</strong> — ${info.rows.toLocaleString()} rows, ${info.columns} columns</p><p>Protected Attributes: ${info.protected_attributes.map(a=>`<span class="attr-tag">${a}</span>`).join(' ') || 'None detected'}</p>` : '<h3>📁 Dataset</h3><p>No dataset loaded</p>';

    if (audit) {
        const worstSev = Object.values(audit.severity).includes('red') ? 'red' : Object.values(audit.severity).includes('yellow') ? 'yellow' : 'green';
        document.getElementById('report-audit').innerHTML = `<h3>🔍 Bias Audit Results</h3>
            <div class="summary-banner severity-${worstSev}" style="margin-bottom:1rem">${audit.summary}</div>
            <div class="info-grid">
                <div class="info-item"><div class="info-value">${audit.disparate_impact.toFixed(3)}</div><div class="info-label">Disparate Impact</div></div>
                <div class="info-item"><div class="info-value">${audit.demographic_parity_diff.toFixed(3)}</div><div class="info-label">Dem. Parity Diff</div></div>
                <div class="info-item"><div class="info-value">${audit.equal_opportunity_diff.toFixed(3)}</div><div class="info-label">Equal Opp. Diff</div></div>
                <div class="info-item"><div class="info-value">${(audit.overall_accuracy*100).toFixed(1)}%</div><div class="info-label">Accuracy</div></div>
            </div>`;
    } else {
        document.getElementById('report-audit').innerHTML = '<h3>🔍 Bias Audit</h3><p>No audit has been run yet.</p>';
    }

    if (mit) {
        const accStr = (mit.accuracy_tradeoff * 100).toFixed(2);
        document.getElementById('report-mitigation-summary').innerHTML = `<h3>🔧 Mitigation Results</h3>
            <p><strong>Strategy:</strong> ${mit.strategy_name}</p><p style="color:var(--text-secondary)">${mit.strategy_description}</p>
            <div class="info-grid" style="margin-top:1rem">
                <div class="info-item"><div class="info-value" style="color:var(--success)">${mit.after.disparate_impact.toFixed(3)}</div><div class="info-label">DI After</div></div>
                <div class="info-item"><div class="info-value">${mit.after.demographic_parity_diff.toFixed(3)}</div><div class="info-label">DP Diff After</div></div>
                <div class="info-item"><div class="info-value">${accStr}%</div><div class="info-label">Accuracy Change</div></div>
            </div>`;
    } else {
        document.getElementById('report-mitigation-summary').innerHTML = '<h3>🔧 Mitigation</h3><p>No mitigation applied yet.</p>';
    }

    // Recommendations
    const recs = [];
    if (audit) {
        if (audit.disparate_impact < 0.8) recs.push('Disparate Impact is below 0.8 — consider mitigation before deployment.');
        if (Math.abs(audit.demographic_parity_diff) > 0.1) recs.push('Significant Demographic Parity difference detected across groups.');
        if (Math.abs(audit.equal_opportunity_diff) > 0.1) recs.push('Equal Opportunity difference indicates unequal error rates.');
    }
    if (mit && Math.abs(mit.accuracy_tradeoff) < 0.02) recs.push('Mitigation improved fairness with minimal accuracy loss — recommend deploying mitigated model.');
    if (!recs.length) recs.push('Complete all analysis steps to receive recommendations.');
    document.getElementById('report-recommendations').innerHTML = `<h3>💡 Recommendations</h3><ul>${recs.map(r=>`<li>${r}</li>`).join('')}</ul>`;
}

function printReport() { window.print(); }
