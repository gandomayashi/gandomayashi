const SEQ_RAMP = ['#cde2fb','#86b6ef','#3987e5','#256abf','#0d366b'];

function card(title, sub, bodyBuilder, extraClass=''){
  const c = document.createElement('div');
  c.className = 'card '+extraClass;
  const h = document.createElement('h3'); h.textContent = title; c.appendChild(h);
  if(sub){ const p = document.createElement('p'); p.className='sub'; p.textContent = sub; c.appendChild(p); }
  const body = document.createElement('div');
  c.appendChild(body);
  requestAnimationFrame(()=> bodyBuilder(body));
  return c;
}

function statTile(value, label){
  const c = document.createElement('div'); c.className='card stat-tile';
  const v = document.createElement('div'); v.className='value'; v.textContent = value;
  const l = document.createElement('div'); l.className='label'; l.textContent = label;
  c.appendChild(v); c.appendChild(l);
  return c;
}

/* ============ OVERVIEW ============ */
function buildOverview(){
  const root = document.getElementById('tab-overview');
  root.innerHTML='';
  const g1 = document.createElement('div'); g1.className='grid cols-4';
  const avgOverall = Object.values(DATA.rating_overall_avg).reduce((a,b)=>a+b,0)/RATING_COLS.length;
  g1.appendChild(statTile(fmtInt(DATA.total_reviews), 'کل نظرات ثبت‌شده'));
  g1.appendChild(statTile(DATA.airlines.length, 'تعداد ایرلاین‌ها'));
  g1.appendChild(statTile(fmt(avgOverall,2)+' / 5', 'میانگین کلی امتیاز'));
  g1.appendChild(statTile(DATA.date_range[0].slice(0,7)+' — '+DATA.date_range[1].slice(0,7), 'بازه زمانی پروازها'));
  root.appendChild(g1);

  const g2 = document.createElement('div'); g2.className='grid cols-2'; g2.style.marginTop='14px';
  const counts = Object.entries(DATA.review_counts).sort((a,b)=>b[1]-a[1]).map(([k,v])=>({label:k,value:v}));
  g2.appendChild(card('تعداد نظرات به تفکیک ایرلاین', 'مرتب‌شده بر اساس حجم نظرات', body=>{
    renderHBarChart(body, counts, {color: seriesColor(0), leftLabelW:150});
  }, 'span-2'));
  root.appendChild(g2);

  const g3 = document.createElement('div'); g3.className='grid cols-2'; g3.style.marginTop='14px';
  const scores = Object.entries(DATA.overall_score_by_airline).sort((a,b)=>b[1]-a[1]).map(([k,v])=>({label:k,value:v}));
  g3.appendChild(card('رتبه‌بندی ایرلاین‌ها بر اساس میانگین کلی امتیاز', 'میانگین ۷ شاخص امتیازی (از ۵)', body=>{
    renderHBarChart(body, scores, {color: seriesColor(1), leftLabelW:150, fmtValue: v=>fmt(v,2)});
  }, 'span-2'));
  root.appendChild(g3);
}

/* ============ WORDS ============ */
function buildWords(){
  const root = document.getElementById('tab-words');
  root.innerHTML='';

  const topRow = document.createElement('div'); topRow.className='grid cols-2';
  topRow.appendChild(card('ابر کلمات نظرات (همه ایرلاین‌ها)', 'پرتکرارترین واژه‌های متن نظرات مسافران', body=>{
    const img = document.createElement('img'); img.src = 'data:image/png;base64,'+DATA.wordcloud_overall;
    img.style.width='100%'; img.style.borderRadius='8px';
    body.appendChild(img);
  }));
  topRow.appendChild(card('۳۰ واژه پرتکرار نظرات', 'شمارش پس از حذف کلمات رایج (stopwords)', body=>{
    const items = DATA.top_words_overall.slice(0,30).map(([w,c])=>({label:w, value:c}));
    renderHBarChart(body, items, {color: seriesColor(2), leftLabelW:110});
  }));
  root.appendChild(topRow);

  const wcHeader = document.createElement('h3'); wcHeader.style.margin='22px 4px 10px'; wcHeader.style.fontSize='15px';
  wcHeader.textContent = 'ابر کلمات و واژه‌های پرتکرار به تفکیک هر ایرلاین';
  root.appendChild(wcHeader);

  const grid = document.createElement('div'); grid.className='wc-grid';
  DATA.airlines.forEach(airline=>{
    const c = document.createElement('div'); c.className='wc-card';
    const h = document.createElement('h4'); h.textContent = airline + ' ('+fmtInt(DATA.review_counts[airline])+' نظر)';
    c.appendChild(h);
    if(DATA.wordcloud_by_airline[airline]){
      const img = document.createElement('img'); img.src='data:image/png;base64,'+DATA.wordcloud_by_airline[airline];
      c.appendChild(img);
    }
    const words = (DATA.top_words_by_airline[airline]||[]).slice(0,8).map(([w,n])=>w+' ('+n+')').join('، ');
    const p = document.createElement('div'); p.className='cnt'; p.textContent = words;
    c.appendChild(p);
    grid.appendChild(c);
  });
  root.appendChild(grid);
}

/* ============ RATINGS ============ */
function buildRatings(){
  const root = document.getElementById('tab-ratings');
  root.innerHTML='';

  const g1 = document.createElement('div'); g1.className='grid cols-4';
  RATING_COLS.forEach((col,i)=>{
    g1.appendChild(statTile(fmt(DATA.rating_overall_avg[col],2), RATING_LABELS[col]));
  });
  root.appendChild(g1);

  const g2 = document.createElement('div'); g2.className='grid cols-2'; g2.style.marginTop='14px';
  g2.appendChild(card('میانگین ۷ شاخص امتیازی به تفکیک ایرلاین', 'ایرلاین‌ها بر اساس میانگین کلی مرتب شده‌اند — برای مشاهده روی نمودار حرکت دهید', body=>{
    const sortedAirlines = Object.entries(DATA.overall_score_by_airline).sort((a,b)=>b[1]-a[1]).map(x=>x[0]);
    const series = RATING_COLS.map((col,i)=>({
      name: RATING_LABELS[col], color: seriesColor(i),
      values: sortedAirlines.map(a=> DATA.rating_avg_by_airline[col][a] ?? null)
    }));
    const scroller = document.createElement('div'); scroller.style.overflowX='auto';
    const inner = document.createElement('div'); inner.style.minWidth = (sortedAirlines.length*130)+'px';
    scroller.appendChild(inner);
    body.appendChild(scroller);
    renderGroupedBar(inner, sortedAirlines, series, {height:340, maxV:5, decimals:2});
  }, 'span-2'));
  root.appendChild(g2);

  const g3 = document.createElement('div'); g3.className='grid cols-2'; g3.style.marginTop='14px';
  RATING_COLS.forEach((col,idx)=>{
    g3.appendChild(card(RATING_LABELS[col]+' — توزیع امتیازها', 'سهم هر امتیاز از ۱ تا ۵ در کل نظرات', body=>{
      const dist = DATA.rating_distribution[col];
      const row = {label: RATING_LABELS[col], values: {}};
      const segNames = ['1','2','3','4','5'];
      segNames.forEach(k=> row.values[k] = dist[k]||0);
      renderStackedShare(body, [row], segNames, {leftW:4, colorFn: i=>SEQ_RAMP[i]});
    }));
  });
  root.appendChild(g3);
}

/* patch renderStackedShare to support colorFn override without breaking existing calls */
const _origStacked = renderStackedShare;
renderStackedShare = function(container, rows, segNames, opts={}){
  const colorFn = opts.colorFn || (i=>seriesColor(i));
  container.innerHTML='';
  const w = container.clientWidth||700;
  const barH=22, gap=10, leftW=opts.leftW||130, topPad=6;
  const legendH=30;
  const h = rows.length*(barH+gap)-gap+topPad*2+legendH;
  const svg = svgEl('svg',{class:'chart', width:'100%', height:h, viewBox:`0 0 ${w} ${h}`, preserveAspectRatio:'none'});

  const legend=document.createElement('div'); legend.className='legend';
  segNames.forEach((name,i)=>{
    const item=document.createElement('span'); item.className='item';
    const sw=document.createElement('span'); sw.className='swatch'; sw.style.background=colorFn(i);
    const lb=document.createElement('span'); lb.textContent=name;
    item.appendChild(sw); item.appendChild(lb); legend.appendChild(item);
  });
  container.appendChild(legend);

  const plotW = w-leftW-14;
  rows.forEach((row,ri)=>{
    const y = topPad + ri*(barH+gap);
    const total = segNames.reduce((a,name)=>a+(row.values[name]||0),0) || 1;
    let x = leftW;
    if(row.label){
      const lab = svgEl('text',{x:leftW-8,y:y+barH*0.68,'text-anchor':'end',class:'cat-label'});
      lab.textContent=row.label; svg.appendChild(lab);
    }
    segNames.forEach((name,si)=>{
      const val = row.values[name]||0;
      const segW = (val/total)*plotW;
      const rect = svgEl('rect',{x, y, width:Math.max(0,segW-2), height:barH, rx:3, ry:3, fill:colorFn(si), class:'bar'});
      svg.appendChild(rect);
      const hit = svgEl('rect',{x, y, width:segW, height:barH, fill:'transparent'});
      hit.addEventListener('pointermove', e=>{
        const t=document.createElement('div');
        const title=document.createElement('div'); title.className='t-title'; title.textContent=row.label||name; t.appendChild(title);
        const rowEl=document.createElement('div'); rowEl.className='t-row';
        const k=document.createElement('span'); k.className='k'; k.style.background=colorFn(si);
        const n=document.createElement('span'); n.className='n'; n.textContent='امتیاز '+name+': ';
        const v=document.createElement('span'); v.className='v'; v.textContent=fmtInt(val)+' ('+fmt(val/total*100,1)+'%)';
        rowEl.appendChild(k); rowEl.appendChild(n); rowEl.appendChild(v); t.appendChild(rowEl);
        showTooltip(e.clientX, e.clientY, t);
      });
      hit.addEventListener('pointerleave', hideTooltip);
      svg.appendChild(hit);
      x += segW;
    });
  });
  container.appendChild(svg);
};

/* ============ SEGMENTS (traveller type & seat class) ============ */
function buildSegments(){
  const root = document.getElementById('tab-segments');
  root.innerHTML='';

  const g1 = document.createElement('div'); g1.className='grid cols-2';
  const travItems = Object.entries(DATA.traveller_counts).sort((a,b)=>b[1]-a[1]).map(([k,v])=>({label:k,value:v}));
  g1.appendChild(card('توزیع نوع مسافر', 'تعداد نظرات بر اساس نوع سفر', body=>{
    renderHBarChart(body, travItems, {color: seriesColor(3), leftLabelW:120});
  }));
  const seatItems = Object.entries(DATA.seat_type_counts).sort((a,b)=>b[1]-a[1]).map(([k,v])=>({label:k,value:v}));
  g1.appendChild(card('توزیع کلاس پرواز', 'تعداد نظرات بر اساس کلاس صندلی', body=>{
    renderHBarChart(body, seatItems, {color: seriesColor(4), leftLabelW:120});
  }));
  root.appendChild(g1);

  const g2 = document.createElement('div'); g2.className='grid cols-2'; g2.style.marginTop='14px';
  g2.appendChild(card('میانگین امتیاز شاخص‌ها بر اساس نوع مسافر', '', body=>{
    const cats = Object.keys(DATA.traveller_counts).sort((a,b)=>DATA.traveller_counts[b]-DATA.traveller_counts[a]);
    const series = RATING_COLS.map((col,i)=>({name:RATING_LABELS[col], color:seriesColor(i), values: cats.map(c=>DATA.traveller_ratings[col][c] ?? null)}));
    renderGroupedBar(body, cats, series, {height:320, maxV:5, decimals:2});
  }, 'span-2'));
  root.appendChild(g2);

  const g3 = document.createElement('div'); g3.className='grid cols-2'; g3.style.marginTop='14px';
  g3.appendChild(card('میانگین امتیاز شاخص‌ها بر اساس کلاس پرواز', '', body=>{
    const cats = Object.keys(DATA.seat_type_counts).sort((a,b)=>DATA.seat_type_counts[b]-DATA.seat_type_counts[a]);
    const series = RATING_COLS.map((col,i)=>({name:RATING_LABELS[col], color:seriesColor(i), values: cats.map(c=>DATA.seat_type_ratings[col][c] ?? null)}));
    renderGroupedBar(body, cats, series, {height:320, maxV:5, decimals:2});
  }, 'span-2'));
  root.appendChild(g3);

  const g4 = document.createElement('div'); g4.className='grid cols-2'; g4.style.marginTop='14px';
  g4.appendChild(card('سهم کلاس پرواز به تفکیک ایرلاین', 'هر ردیف ۱۰۰٪ از نظرات همان ایرلاین را نشان می‌دهد', body=>{
    const segNames = Object.keys(DATA.seat_type_counts).sort((a,b)=>DATA.seat_type_counts[b]-DATA.seat_type_counts[a]);
    const rows = DATA.airlines.map(a=>({label:a, values: DATA.seat_type_by_airline[a]||{}}));
    renderStackedShare(body, rows, segNames, {leftW:150});
  }, 'span-2'));
  root.appendChild(g4);

  const g5 = document.createElement('div'); g5.className='grid cols-2'; g5.style.marginTop='14px';
  g5.appendChild(card('سهم نوع مسافر به تفکیک ایرلاین', 'هر ردیف ۱۰۰٪ از نظرات همان ایرلاین را نشان می‌دهد', body=>{
    const segNames = Object.keys(DATA.traveller_counts).sort((a,b)=>DATA.traveller_counts[b]-DATA.traveller_counts[a]);
    const rows = DATA.airlines.map(a=>({label:a, values: DATA.traveller_by_airline[a]||{}}));
    renderStackedShare(body, rows, segNames, {leftW:150});
  }, 'span-2'));
  root.appendChild(g5);
}

/* ============ TRENDS ============ */
function buildTrends(){
  const root = document.getElementById('tab-trends');
  root.innerHTML='';

  const g1 = document.createElement('div'); g1.className='grid cols-2';
  g1.appendChild(card('حجم نظرات در طول زمان', 'بر اساس ماه پرواز (date_flown) — همه ایرلاین‌ها', body=>{
    renderLineChart(body, DATA.monthly_overall.months, [{name:'تعداد نظرات', color: seriesColor(0), values: DATA.monthly_overall.count}], {height:280, decimals:0});
  }, 'span-2'));
  root.appendChild(g1);

  const g2 = document.createElement('div'); g2.className='grid cols-2'; g2.style.marginTop='14px';
  g2.appendChild(card('روند میانگین امتیاز در طول زمان', 'یک شاخص را برای مشاهده انتخاب کنید', body=>{
    const controls = document.createElement('div'); controls.className='controls';
    const sel = document.createElement('select'); sel.className='dim-select';
    const opts = [['overall','میانگین کلی'], ...RATING_COLS.map(c=>[c, RATING_LABELS[c]])];
    opts.forEach(([v,l])=>{ const o=document.createElement('option'); o.value=v; o.textContent=l; sel.appendChild(o); });
    controls.appendChild(sel);
    body.appendChild(controls);
    const chartDiv = document.createElement('div');
    body.appendChild(chartDiv);
    function draw(){
      const key = sel.value;
      const series = key==='overall'
        ? [{name:'میانگین کلی', color:seriesColor(1), values: DATA.monthly_overall.avg_overall}]
        : [{name:RATING_LABELS[key], color:seriesColor(1), values: DATA.monthly_by_metric[key].avg}];
      const months = key==='overall' ? DATA.monthly_overall.months : DATA.monthly_by_metric[key].months;
      renderLineChart(chartDiv, months, series, {height:280, minV:1, maxV:5, decimals:2});
    }
    sel.addEventListener('change', draw);
    draw();
  }, 'span-2'));
  root.appendChild(g2);

  const g3 = document.createElement('div'); g3.className='grid cols-2'; g3.style.marginTop='14px';
  g3.appendChild(card('مقایسه روند میانگین کلی امتیاز بین ایرلاین‌ها', 'حداکثر ۸ ایرلاین را هم‌زمان انتخاب کنید', body=>{
    const controls = document.createElement('div'); controls.className='controls';
    const selected = new Set(DATA.airlines.slice(0,6));
    DATA.airlines.forEach((a,idx)=>{
      const chip = document.createElement('button'); chip.className='chip'+(selected.has(a)?' active':'');
      chip.textContent = a; chip.dataset.airline=a;
      chip.addEventListener('click', ()=>{
        if(selected.has(a)){ selected.delete(a); chip.classList.remove('active'); }
        else {
          if(selected.size>=8){ return; }
          selected.add(a); chip.classList.add('active');
        }
        draw();
      });
      controls.appendChild(chip);
    });
    body.appendChild(controls);
    const chartDiv = document.createElement('div');
    body.appendChild(chartDiv);
    function draw(){
      const airlinesOrdered = DATA.airlines.filter(a=>selected.has(a));
      const series = airlinesOrdered.map(a=>{
        const idx = DATA.airlines.indexOf(a);
        return {name:a, color: seriesColor(idx), values: DATA.monthly_by_airline[a] ? DATA.monthly_by_airline[a].avg : []};
      });
      const monthsSample = airlinesOrdered.length ? DATA.monthly_by_airline[airlinesOrdered[0]].months : DATA.monthly_overall.months;
      // align: use combined months as x-axis, map each airline's values onto that axis
      const allMonths = DATA.monthly_overall.months;
      const aligned = series.map(s=>{
        const a = airlinesOrdered[series.indexOf(s)];
        const m = DATA.monthly_by_airline[a].months;
        const map = {}; m.forEach((mm,i)=> map[mm]=DATA.monthly_by_airline[a].avg[i]);
        return {name:s.name, color:s.color, values: allMonths.map(mm=> map[mm]!==undefined? map[mm] : null)};
      });
      renderLineChart(chartDiv, allMonths, aligned, {height:320, minV:1, maxV:5, decimals:2});
    }
    draw();
  }, 'span-2'));
  root.appendChild(g3);
}

/* ============ COMPARE TABLE ============ */
function buildCompare(){
  const root = document.getElementById('tab-compare');
  root.innerHTML='';
  const c = card('جدول مقایسه کامل ایرلاین‌ها', 'روی سربرگ ستون‌ها کلیک کنید تا مرتب شود', body=>{
    const wrapper = document.createElement('div'); wrapper.style.overflowX='auto';
    const table = document.createElement('table'); table.className='data-table';
    const cols = [
      {key:'airline', label:'ایرلاین'},
      {key:'count', label:'تعداد نظرات'},
      ...RATING_COLS.map(c=>({key:c, label:RATING_LABELS[c]})),
      {key:'overall', label:'میانگین کلی'},
    ];
    let rows = DATA.airlines.map(a=>{
      const r = {airline:a, count: DATA.review_counts[a], overall: DATA.overall_score_by_airline[a]};
      RATING_COLS.forEach(col=> r[col]=DATA.rating_avg_by_airline[col][a]);
      return r;
    });
    let sortKey='overall', sortDir=-1;
    function renderTable(){
      rows.sort((a,b)=> (a[sortKey]>b[sortKey]?1:a[sortKey]<b[sortKey]?-1:0)*sortDir);
      table.innerHTML='';
      const thead=document.createElement('thead'); const trh=document.createElement('tr');
      cols.forEach(col=>{
        const th=document.createElement('th'); th.textContent = col.label + (sortKey===col.key ? (sortDir===1?' ▲':' ▼') : '');
        th.addEventListener('click', ()=>{
          if(sortKey===col.key) sortDir*=-1; else { sortKey=col.key; sortDir = col.key==='airline'?1:-1; }
          renderTable();
        });
        trh.appendChild(th);
      });
      thead.appendChild(trh); table.appendChild(thead);
      const tbody=document.createElement('tbody');
      rows.forEach(r=>{
        const tr=document.createElement('tr');
        cols.forEach(col=>{
          const td=document.createElement('td');
          if(col.key==='airline') td.textContent = r.airline;
          else if(col.key==='count') td.textContent = fmtInt(r.count);
          else td.textContent = fmt(r[col.key],2);
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
    }
    renderTable();
    wrapper.appendChild(table);
    body.appendChild(wrapper);
  }, 'span-2');
  const grid = document.createElement('div'); grid.className='grid cols-2';
  grid.appendChild(c);
  root.appendChild(grid);
}
