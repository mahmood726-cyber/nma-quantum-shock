document.addEventListener('DOMContentLoaded', () => {
    const data = window.__SHOCK_DATA__;
    if (!data) return;

    document.getElementById('auditInfo').innerHTML = `
        <p>Target: ${data.audit.target}</p>
        <p>Method: ${data.audit.methodology}</p>
        <p>Stamp: ${data.audit.timestamp}</p>
    `;

    const grid = document.getElementById('resultsGrid');
    grid.innerHTML = data.results.map(r => `
        <div class="card ${r.status.toLowerCase()}">
            <span class="badge ${r.status === 'RETRACTED' ? 'badge-red' : (r.status === 'SHOCKED' ? 'badge-orange' : 'badge-green')}">${r.status}</span>
            <h3 style="margin: 0 0 1rem 0;">${r.treatment}</h3>
            
            <p style="font-size: 0.7rem; color: #94a3b8; margin: 0.5rem 0 0.2rem 0;">Reliability: ${(r.reliability * 100).toFixed(0)}%</p>
            <div class="chart-bar"><div class="chart-fill" style="width: ${r.reliability * 100}%; background: ${r.reliability < 0.5 ? '#ef4444' : '#10b981'}"></div></div>

            <p style="font-size: 0.7rem; color: #94a3b8; margin: 1rem 0 0.2rem 0;">SUCRA Base: ${(r.sucra_base * 100).toFixed(1)}%</p>
            <div class="chart-bar"><div class="chart-fill fill-gold" style="width: ${r.sucra_base * 100}%"></div></div>

            <p style="font-size: 0.7rem; color: #94a3b8; margin: 0.5rem 0 0.2rem 0;">SUCRA Shocked: ${(r.sucra_shocked * 100).toFixed(1)}%</p>
            <div class="chart-bar"><div class="chart-fill fill-blue" style="width: ${r.sucra_shocked * 100}%"></div></div>

            <p style="font-size: 0.6rem; color: #475569; margin-top: 1rem;">Topological Fracture: ${r.fracture_score.toFixed(2)}</p>
        </div>
    `).join('');
});
