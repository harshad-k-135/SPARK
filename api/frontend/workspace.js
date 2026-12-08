(() => {
  'use strict';
  const legacy = document.getElementById('legacy-content');
  const playground = document.getElementById('playground-content');
  const benchmark = document.getElementById('benchmark-content');
  const architecture = document.getElementById('architecture-content');
  const intro = legacy.querySelector('.intro');
  const layout = legacy.querySelector('.layout');
  const generation = layout.querySelector('.panel');
  const tuning = layout.querySelectorAll('.panel')[1];
  const shell = document.createElement('div');
  shell.className = 'playground-grid';
  shell.append(generation);
  const aside = document.createElement('aside');
  aside.className = 'workspace-aside';
  aside.innerHTML = '<div class="aside-card"><p class="workspace-kicker">SESSION</p><h2>On your machine</h2><p>Your prompt is processed by the local SPARK CUDA worker.</p><div><span>Backend</span><strong>CUDA</strong></div><div><span>Sampling</span><strong>Greedy</strong></div><div><span>Context</span><strong>2,048 tokens</strong></div></div><a href="#benchmarks" class="aside-link"><span>PERFORMANCE</span><strong>Explore benchmarks</strong><small>Compare SPARK and llama.cpp on your GPU.</small></a>';
  shell.append(aside);
  playground.append(intro, shell);
  benchmark.append(legacy.querySelector('.match'), tuning, document.getElementById('experiments'));
  architecture.append(document.getElementById('pipeline'));
  function navigate() {
    const hash = location.hash.slice(1);
    const aliases = {live:'playground', 'match-title':'benchmarks', tuning:'benchmarks',
      experiments:'benchmarks', pipeline:'architecture'};
    const target = aliases[hash] || (['playground', 'benchmarks', 'architecture'].includes(hash) ? hash : 'playground');
    for (const view of document.querySelectorAll('.workspace-view')) view.hidden = view.id !== target;
    for (const link of document.querySelectorAll('[data-workspace]')) {
      if (link.dataset.workspace === target) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    if (aliases[hash]) document.getElementById(hash)?.scrollIntoView();
    else window.scrollTo(0, 0);
  }
  addEventListener('hashchange', navigate);
  navigate();
})();
