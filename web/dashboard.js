/* HeartWise V2 • local interface. build.py supplies JSON from the training run. */
function mountDashboard(root, model, report) {
  "use strict";
  const q = selector => root.querySelector(selector);
  const qa = selector => [...root.querySelectorAll(selector)];
  const names = {lr:"Logistic Regression",rf:"Random Forest",svm:"SVM (RBF)"};
  const keys = Object.keys(names);
  const field = (name, label, short, options, unit="") => ({name,label,short,options,unit});
  const yn = {0:"No",1:"Yes"};
  // Keep the original UCI column order independent of the order of the form.
  const fields = [
    field("age","Age","Age",[29,77],"years"),
    field("sex","Sex as recorded","Sex",{0:"Female",1:"Male"}),
    field("cp","Chest pain type","Chest pain type",{1:"Typical angina",2:"Atypical angina",3:"Non-anginal pain",4:"Asymptomatic"}),
    field("trestbps","Resting blood pressure","Resting BP",[94,200],"mm Hg"),
    field("chol","Serum cholesterol","Cholesterol",[126,564],"mg/dL"),
    field("fbs","Fasting glucose > 120 mg/dL","Fasting glucose",yn),
    field("restecg","Resting ECG","Resting ECG",{0:"Normal",1:"ST–T abnormality",2:"Probable or definite LV hypertrophy"}),
    field("thalach","Maximum heart rate","Maximum HR",[71,202],"bpm"),
    field("exang","Exercise-induced angina","Exercise angina",yn),
    field("oldpeak","ST depression vs rest","ST depression",[0,6.2,0.1]),
    field("slope","Peak exercise ST slope","ST slope",{1:"Upsloping",2:"Flat",3:"Downsloping"}),
    field("ca","Vessels coloured by fluoroscopy","Vessel count",{0:"0",1:"1",2:"2",3:"3"}),
    field("thal","Thal test result","Thal result",{3:"Normal",6:"Fixed defect",7:"Reversible defect"})
  ];
  if (fields.some((f,i)=>model.feature_order[i]!==f.name) || model.default!==report.default)
    throw Error("Inconsistent model and report. Rebuild both with train.py.");
  const samples = [
    [54,1,3,132,238,0,0,146,0,1.2,2,1,3],
    [46,0,2,120,215,0,0,162,0,0.6,1,0,3],
    [62,0,4,144,260,1,2,136,1,1.6,2,0,7]
  ];
  const steps = [
    ["Profile",[0,1,2,3]],
    ["Tests",[4,5,6,11,12]],
    ["Exercise",[7,8,9,10]]
  ];
  let page=0, profile=0, step=0, chosen=model.default, values=samples[0].slice(), comparison="test", matrixKey=model.default;
  let deltas=[], invalid=false;
  const icons = {
    pulse:'<path d="M2 12h5l3-9 4 18 3-9h5"/>',
    compare:'<path d="M4 4v16h17M9 15v-4m5 4V5m5 10V9"/>',
    book:'<path d="M3 5q5-2 9 1 4-3 9-1v14q-4-2-9 1-4-3-9-1zM12 6v14"/>',
    reset:'<path d="M4 4v6h6M4 10a8 8 0 1 1 1 7"/>',
    back:'<path d="M19 12H5m6-6-6 6 6 6"/>',
    next:'<path d="M5 12h14m-6-6 6 6-6 6"/>',
    check:'<path d="m5 12 4 4L19 6"/>',
    down:'<path d="m6 9 6 6 6-6"/>',
    close:'<path d="m6 6 12 12M18 6 6 18"/>',
    sliders:'<path d="M3 7h4m4 0h10M3 17h10m4 0h4"/><circle cx="9" cy="7" r="2.5"/><circle cx="15" cy="17" r="2.5"/>',
    info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.4"/>',
    lock:'<rect x="5" y="10" width="14" height="11" rx="3"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v1"/>',
    cpu:'<rect x="5" y="5" width="14" height="14" rx="3"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/><rect x="9" y="9" width="6" height="6" rx="1"/>',
    list:'<path d="M9 5h12M9 12h12M9 19h12M3 5h1m-1 7h1m-1 7h1"/>'
  };
  const icon = (name,size=18) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;
  const logo=`<svg viewBox="0 0 40 38" width="36" height="34" aria-hidden="true">
    <path fill="#087b72" d="M20 36C16 32 1 23 1 12a10.5 10.5 0 0 1 19-6 10.5 10.5 0 0 1 19 6C39 23 24 32 20 36Z"/>
    <path d="M3 18h9l3.2-6 4 12 4.8-16 3.5 10H37" fill="none" stroke="white" stroke-width="2.4" stroke-linejoin="round"/></svg>`;
  const avatar = i => {
    const [bg,shirt,skin,hair]=[["#c9eee3","#277875","#e6ad83","#1d3945"],["#fce5d8","#b35a48","#c3835c","#402f38"],["#e3e5fc","#7067a7","#e6af8e","#727581"]][i];
    return `<svg width="40" height="40" viewBox="0 0 48 48" aria-hidden="true">
      <defs><clipPath id="crop${i}"><circle cx="24" cy="24" r="24"/></clipPath></defs>
      <g clip-path="url(#crop${i})"><rect width="48" height="48" fill="${bg}"/>
      ${i ? `<path fill="${hair}" d="M11 33C13 27 6 7 24 7S35 23 38 34Z"/>` : ""}
      <path fill="${shirt}" d="M3 50Q6 35 24 34Q42 35 45 50Z"/><path fill="${skin}" d="M20 28v7q4 6 8 0v-7"/>
      <path opacity=".18" d="M20 31l7 4 1-5Z"/><path fill="${skin}" d="M14 19q0-10 10-10t10 10l-1 7c-2 9-14 11-18 0Z"/>
      <path fill="${hair}" d="${i===0?'M14 21Q7 5 24 6q15 0 10 16l-3-8q-7 4-14 1Z':i===1?'M13 25Q8 9 24 8q14 0 11 19l-6-13q-5 6-13 6Z':'M14 24Q8 9 21 10q7-7 14 5l-1 7-10-9q-3 5-8 5Z'}"/>
      <g fill="#253544"><circle cx="20" cy="22" r="1"/><circle cx="28" cy="22" r="1"/></g>
      <path d="M22 27q2 2 4 0" fill="none" stroke="#8f5043" stroke-linecap="round"/>
      ${i===0?'<path d="M14 24q5 11 10 6 4 4 10-6-1 10-10 10t-10-10" fill="#46515b"/>':""}
      </g></svg>`;
  };
  const caseName = i => "Case " + "ABC"[i];
  const edited = () => values.some((v,i) => v!==samples[profile][i]);
  const pretty = (i,v) => Array.isArray(fields[i].options) ? (i===9?v.toFixed(1):v) + " "+fields[i].unit : fields[i].options[v];
  const sign = d => (Math.abs(d)<0.05?"":d>0?"+":"−")+Math.abs(d).toFixed(1);
  const title = (text,sub,aside="")=>`<div class="title"><div><h1>${text}</h1><p>${sub}</p></div>${aside}</div>`;
  const picker = (id,label,value)=>`<div class="select"><select id="${id}" aria-label="${label}">${keys.map(k=>`<option value="${k}" ${k===value?"selected":""}>${names[k]}</option>`).join("")}</select>${icon("down",16)}</div>`;

  root.innerHTML=`<div class="mast"><div class="wrap bar">
    <div class="brand">${logo}HeartWise<span>V2</span></div>
    <nav aria-label="Dashboard">${["Case explorer","Compare models","Data & method"].map((n,i)=>`<button data-page="${i}">${icon(["pulse","compare","book"][i],17)}${n}</button>`).join("")}</nav>
    <div class="local">${icon("lock",15)} Local demo</div>
  </div></div>
  <main class="wrap"></main>
  <div class="wrap foot"><span>HeartWise &nbsp; / &nbsp; UCI Heart Disease · Cleveland</span><span>Educational use only &nbsp;·&nbsp; Fictional inputs only</span></div>
  <dialog aria-labelledby="dialog-heading"><div class="modal"></div></dialog>`;
  const main=q("main");
  function render() {
    qa("[data-page]").forEach(b=>b.setAttribute("aria-current",+b.dataset.page===page?"page":"false"));
    if(page===0) explorer();
    if(page===1) compare();
    if(page===2) method();
  }
  function explorer() {
    main.innerHTML=title("Case explorer","Use fictional data only. Each change updates the score on this device.",
      `<div class="model-choice">${icon("cpu",18)}<label for="model">Model</label>${picker("model","Model",chosen)}</div>`)+
      `<div class="columns">
      <section class="card entry">
        <div class="row"><h2>Fictional examples</h2><button class="link" id="reset">${icon("reset",16)} Reset case</button></div>
        <div class="cases">${samples.map((a,i)=>`<button data-case="${i}" aria-pressed="${i===profile}">${avatar(i)}
          <span><strong>${caseName(i)}</strong><small>${a[0]} · ${pretty(1,a[1])}</small></span></button>`).join("")}</div>
        <button class="mini" id="jump-score"></button>
        <div class="steps">${steps.map(([s],i)=>`<button data-step="${i}" aria-current="${i===step?'step':'false'}" class="${i<step?'past':''}"><b>${i<step?icon("check",15):i+1}</b>${s}</button>`).join("")}</div>
        <div class="fields">${steps[step][1].map(inputControl).join("")}</div>
        <div class="actions row">
        ${step===0?' <span class="hint">Step 1 of 3</span>':`<button class="link" data-step="${step-1}">${icon("back",17)} Back</button>`}
        ${step<2?`<button class="primary" data-step="${step+1}">Next · ${steps[step+1][0]} ${icon("next")}</button>`:`<button class="primary" id="review">Review case ${icon("list")}</button>`}
        </div>
      </section>
      <div class="rail"><div id="score" aria-live="polite" aria-atomic="true"></div><section class="card" id="why"></section></div>
      </div>`;
    q("#model").onchange=e=>{chosen=e.target.value;update();};
    qa(".fields input, .fields select").forEach(el=>el.addEventListener("input",readFields));
    readFields();
  }

  function inputControl(i) {
    const {name,label,options,unit}=fields[i], v=values[i], id="in-"+name;
    if(Array.isArray(options)) {
      const [lo,hi,inc=1]=options;
      return `<div class="field"><label for="${id}">${label}</label>
        <div class="number"><input type="number" id="${id}" data-field="${i}" required min="${lo}" max="${hi}" step="${inc}" value="${v}" aria-describedby="${id}-info" autocomplete="off" inputmode="${inc===1?'numeric':'decimal'}"><span>${unit}</span></div>
        <small id="${id}-info" class="range">${lo}–${hi} ${unit}</small></div>`;
    }
    const entries=Object.entries(options);
    if(entries.length===2 || i===11)
      return `<fieldset class="field"><legend>${label}</legend><div class="segments">
        ${entries.map(([key,text])=>`<label><input type="radio" name="${id}" data-field="${i}" value="${key}" ${+key===v?"checked":""}><span>${text}</span></label>`).join("")}</div></fieldset>`;
    return `<div class="field ${i===6?'wide':''}"><label for="${id}">${label}</label>
      <div class="select"><select id="${id}" data-field="${i}">${entries.map(([key,text])=>`<option value="${key}" ${+key===v?'selected':''}>${text}</option>`).join("")}</select>${icon("down",17)}</div></div>`;
  }
  function readFields() {
    invalid=false;
    qa("[data-field]").forEach(el=>{
      if(el.type==="radio" && !el.checked) return;
      if(!el.validity.valid) invalid=true;
      el.setAttribute("aria-invalid",!el.validity.valid);
      if(el.validity.valid) values[+el.dataset.field]=Number(el.value);
    });
    update();
  }
  function update() {
    q("#reset").disabled=!(invalid||edited()||step);
    qa("[data-step],#review").forEach(b=>b.disabled=invalid);
    const name=caseName(profile)+(edited()?" · Edited":"");
    if(invalid) {
      q("#jump-score").disabled=true;
      q("#jump-score").textContent="Check the highlighted inputs below";
      q("#score").innerHTML='<h2>Score paused</h2><p>Enter a valid value in the range shown. Use whole numbers except for ST depression, which accepts tenths.</p>';
      q("#why").innerHTML='<h2>Why this score?</h2><p>Correct the highlighted inputs to see their effects.</p>';
      return;
    }
    const score=HeartEngine.score(model,chosen,values);
    q("#jump-score").disabled=false;
    q("#jump-score").innerHTML='Educational score <strong>'+score.toFixed(1)+' / 100</strong><span>Details '+icon("down",15)+'</span>';
    const positive=chosen==="svm"?score>=50:score>50;
    const label=positive?"1 · Presence":"0 · Absence";
    deltas=HeartEngine.explain(model,chosen,values);
    q("#score").innerHTML=`<div class="score-top">
      <div class="gauge" role="img" aria-label="${score.toFixed(1)} out of 100">
        <svg viewBox="0 0 150 150" aria-hidden="true"><circle cx="75" cy="75" r="63" stroke="#345569" stroke-width="11" fill="none"/>
        <circle cx="75" cy="75" r="63" stroke="#7fe4ce" stroke-width="11" fill="none" pathLength="100" stroke-dasharray="${score} 100" stroke-linecap="${score?'round':'butt'}" transform="rotate(-90 75 75)"/></svg>
        <div><strong id="points">${score.toFixed(1)}</strong><small>OUT OF 100</small></div>
      </div>
      <div class="result"><small>${name}</small><h2>Educational model score</h2><div class="class-label">Class ${label}</div></div>
      </div>
      <div class="advisory">${icon("info",17)}<span>This score is not a clinical probability or a diagnosis.</span></div>`;
    const order=deltas.map((d,i)=>({d,i})).sort((a,b)=>Math.abs(b.d)-Math.abs(a.d)).slice(0,4);
    const max=Math.max(0.01,Math.abs(order[0].d));
    q("#why").innerHTML=`<div class="row"><h2>Why this score?</h2><button class="link" id="details">All inputs ${icon("next",16)}</button></div>
      <p>Change in points versus a training reference, one input at a time.</p>
      <div class="drivers">${order.map(({d,i})=>`<div class="driver ${d<0?"negative":"positive"}">
        <span>${fields[i].short}</span><div class="scale"><i style="width:${Math.abs(d)/max*49}%"></i></div><b>${sign(d)}</b>
      </div>`).join("")}</div>
      <div class="legend"><span><i></i>Lower score</span><span><i></i>Higher score</span></div>`;
  }

  function review() {
    q(".modal").innerHTML=`<div class="row"><h2 id="dialog-heading">${caseName(profile)}${edited()?" · Edited":""} — all inputs</h2><button class="link" id="close" aria-label="Close">${icon("close",22)}</button></div>
      <p>${names[chosen]} · Educational score ${HeartEngine.score(model,chosen,values).toFixed(1)} / 100</p>
      <p>Each difference is the original score minus the score after replacing just that input. A plus sign means the case value raised the score relative to the reference.</p>
      <table class="detail"><thead><tr><th>Input</th><th>Case</th><th>Reference</th><th>Points</th></tr></thead>
      <tbody>${fields.map((f,i)=>`<tr><th>${f.label}</th><td>${pretty(i,values[i])}</td><td>${pretty(i,model.reference[i])}</td><td class="${deltas[i]<0?'negative':'positive'}">${sign(deltas[i])}</td></tr>`).join("")}</tbody></table>
      <p>References are rounded training medians for continuous inputs and the most frequent training values for categories and vessel count. These differences do not add up to the score. Substitutions can be unrealistic and cannot establish cause or guide treatment.</p>
      <button id="done" class="primary">Back to case</button>`;
    q("dialog").showModal();
    q("dialog").scrollTop=0;
  }

  const fmt = (k,x) => k==="auc"?x.toFixed(3):(x*100).toFixed(1)+"%";
  const metrics={accuracy:"Accuracy",precision:"Precision",recall:"Recall",f1:"F1",auc:"ROC AUC"};
  const colors={lr:"#087b72",rf:"#cf5a36",svm:"#6655b8"};
  const dash={lr:"none",rf:"8 3",svm:"3 3"};
  function roc() {
    const x=f=>49+380*f, y=t=>232-218*t;
    return `<svg class="roc" role="img" aria-label="Held-out ROC curves. Exact areas are listed below." viewBox="0 0 452 280">
      ${[0,.25,.5,.75,1].map(v=>`<path d="M${x(v)} 14V232M49 ${y(v)}H429" stroke="#dce6e9"/><text x="${x(v)}" y="249">${v}</text><text x="30" y="${y(v)+4}">${v}</text>`).join("")}
      <path d="M49 232L429 14" stroke="#83939c" stroke-dasharray="5 5"/>
      ${[...keys].reverse().map(k=>`<polyline points="${report.models[k].roc.map(([a,b])=>x(a)+","+y(b)).join(" ")}" stroke="${colors[k]}" fill="none" stroke-dasharray="${dash[k]}" stroke-width="2.7" stroke-linejoin="round"/>`).join("")}
      <text x="239" y="273">False positive rate</text>
      <text transform="translate(10 123) rotate(-90)">True positive rate</text></svg>
      <div class="curves">${keys.map(k=>`<span><svg width="24" height="10" aria-hidden="true"><path d="M0 5H24" stroke="${colors[k]}" stroke-dasharray="${dash[k]}" stroke-width="3"/></svg>${names[k]} <b>${fmt("auc",report.models[k].test.auc)}</b></span>`).join("")}</div>`;
  }
  function matrix() {
    const [[tn,fp],[fn,tp]]=report.models[matrixKey].matrix;
    q("#matrix").innerHTML=`<table aria-label="Confusion matrix for ${names[matrixKey]}"><thead><tr><td></td><th>Predicted 0</th><th>Predicted 1</th></tr></thead>
      <tbody><tr><th>Actual 0</th><td class="correct">${tn}<small>True negative</small></td><td>${fp}<small>False positive</small></td></tr>
      <tr><th>Actual 1</th><td>${fn}<small>False negative</small></td><td class="correct">${tp}<small>True positive</small></td></tr></tbody></table>
      <p>${tn+tp} of ${report.n_test} correctly classified. The model missed ${fn} positive records and flagged ${fp} negative records.</p>`;
  }
  function compare() {
    const cv=comparison==="cv";
    main.innerHTML=title("Compare models","Three classifiers share one stratified split and the same five training folds.")+
      `<section class="card metrics">
      <div class="row"><h2>${cv?"Training cross-validation":"Held-out performance"}</h2>
      <div class="switch"><button data-metric="test" aria-pressed="${!cv}">Test · ${report.n_test}</button><button data-metric="cv" aria-pressed="${cv}">5-fold CV · ${report.n_train}</button></div></div>
      <p>${cv?"Each cell shows the mean ± population standard deviation over five folds.":"The test set has 33 negative and 28 positive labels. Positive means UCI disease presence."}</p>
      <table class="scores"><thead><tr><th>Model</th>${Object.values(metrics).map(v=>`<th>${v}</th>`).join("")}</tr></thead>
        <tbody>${keys.map(k=>`<tr><th>${names[k]}${k===model.default?'<small>Default</small>':''}</th>
        ${Object.keys(metrics).map(m=>{
          const stats=report.models[k][comparison][m];
          return `<td data-label="${metrics[m]}">${cv?fmt(m,stats[0])+' <span>± '+fmt(m,stats[1])+'</span>':fmt(m,stats)}</td>`;
        }).join("")}</tr>`).join("")}</tbody></table>
      <div class="note">${icon("info")}<span>${names[model.default]} had the highest mean training-fold ROC AUC (${fmt("auc",report.models[model.default].cv.auc[0])}). We chose it before testing. A difference of one correct test case changes accuracy by ${(100/report.n_test).toFixed(2)} percentage points.</span></div>
      </section>
      <div class="twin">
        <section class="card"><h2>ROC curves</h2><p>Held-out ranking across classification thresholds. The grey diagonal represents chance.</p>${roc()}</section>
        <section class="card"><div class="row"><h2>Confusion matrix</h2>${picker("matrix-model","Confusion matrix model",matrixKey)}</div>
        <p>Held-out counts at the model’s default threshold. Rows show actual labels.</p><div id="matrix"></div></section>
      </div>
      <details class="card"><summary>How to read the metrics</summary>
      <p>Accuracy counts correct labels across all test cases. Precision is the share of predicted positives that were positive. Recall is the share of actual positives detected. F1 is their harmonic mean. ROC AUC measures how well the model ranks positives above negatives across thresholds. A perfect ranking scores 1.0.</p>
      <p>Cross-validation summaries describe fold variation. They do not provide confidence intervals or evidence of clinical performance.</p></details>`;
    q("#matrix-model").onchange=e=>{matrixKey=e.target.value;matrix();};
    matrix();
  }
  function method() {
    main.innerHTML=title("Data & method","A reproducible classification experiment using the Cleveland records from UCI Heart Disease, ID 45.")+
      `<div class="stats">${[[303,"Historical records"],[13,"Input fields"],[report.n_train,"Training rows"],[report.n_test,"Held-out rows"]].map(([n,t])=>`<div><strong>${n}</strong>${t}</div>`).join("")}</div>
      <div class="twin">
      <section class="card"><h2>From data to model</h2>
        <h3>01 &nbsp; Define the target</h3><p>UCI records angiographic disease status. We map num = 0 to absence (164 cases) and num = 1–4 to presence (139 cases). The label describes the original examination. It cannot tell us about future risk.</p>
        <h3>02 &nbsp; Keep the test rows separate</h3><p>An 80/20 stratified split uses seed 42. Each classifier uses the same five shuffled, stratified folds within the 242 training records. We keep all rows, including four missing vessel counts and two missing thal results.</p>
        <h3>03 &nbsp; Fit within each fold</h3><p>The pipeline fills numeric gaps with the median, then standardises the values. It fills categorical gaps with the mode and one-hot encodes them. Each fold learns these steps from its training rows alone.</p>
        <h3>04 &nbsp; Select once and evaluate</h3><p>We choose the default by mean training-fold ROC AUC. Each pipeline is then fitted on all training rows and evaluated on the 61 held-out records. The app loads those same fitted models locally.</p>
      </section>
      <section class="card"><h2>What the scores mean</h2>
        <h3>Logistic Regression</h3><p>A weighted sum of transformed features passes through a sigmoid. The result is multiplied by 100 to show support for class 1.</p>
        <h3>Random Forest</h3><p>Each of 150 trees reports its leaf’s share of class 1 training observations. The displayed score is 100 times the average share.</p>
        <h3>Support Vector Machine</h3><p>The RBF kernel compares examples in transformed feature space. We apply a sigmoid to the signed decision margin and multiply by 100. This preserves ranking without calibrating probabilities.</p>
        <div class="note">${icon("info")}<span>Higher values favour the presence label. The decision boundary is 50 before rounding. An exact tie goes to class 0 for the forest and logistic model, and class 1 for the SVM. Score sizes across models are not directly comparable.</span></div>
      </section></div>
      <section class="card limitations"><h2>Limits of the experiment</h2>
      <p>These scores are educational. They give neither a clinical probability nor a diagnosis. This small historical sample comes from a single centre and includes specialised test findings. The sex field has only two recorded categories. Performance may change in other groups, time periods or settings. We have no external validation or evidence for screening use.</p>
      <p>All three examples are invented. Use fictional inputs only. The dashboard performs inference in this tab and does not save your entries. Reloading resets the case.</p></section>
      <details class="card"><summary>Field guide · 13 inputs</summary>
      <p>These are observed ranges and UCI categories, not medical reference intervals. Resting pressure is recorded on admission. LV means left ventricular. ST depression is exercise-induced relative to rest. The vessel count is the number coloured by fluoroscopy.</p>
      <div class="dictionary">${fields.map(f=>`<div><b>${f.name}</b><span>${f.label}<small>${Array.isArray(f.options)?f.options.slice(0,2).join("–")+" "+f.unit:Object.entries(f.options).map(([k,t])=>k===t?t:k+" = "+t).join(" · ")}</small></span></div>`).join("")}</div></details>
      <div class="credit">Heart Disease · A. Janosi, W. Steinbrunn, M. Pfisterer & R. Detrano · UCI Machine Learning Repository · DOI 10.24432/C52P4X · CC BY 4.0<br>Original CSV included unchanged. Target recoding and preprocessing are described above. Full attribution and links are in the README.</div>`;
  }

  // Delegate clicks once so rerendering the form does not stack event handlers.
  root.onclick=e=>{
    const button=e.target.closest("button");
    if(!button || button.disabled) return;
    const d=button.dataset;
    if(d.page!==undefined) {
      page=+d.page; render();
      root.scrollIntoView({block:"start"});
    } else if(d.case!==undefined || button.id==="reset") {
      profile=d.case!==undefined?+d.case:profile;
      values=samples[profile].slice();step=0;explorer();
      q(`[data-case="${profile}"]`).focus({preventScroll:true});
    } else if(d.step!==undefined) {
      step=+d.step;explorer();
      const current=q(".steps [aria-current=step]");
      current.focus({preventScroll:true});
      if(current.getBoundingClientRect().top<0) current.scrollIntoView({block:"start"});
    } else if(button.id==="jump-score") {
      q("#score").scrollIntoView({block:"start"});
      q("#details").focus({preventScroll:true});
    } else if(d.metric) {
      comparison=d.metric;compare();q(`[data-metric="${comparison}"]`).focus({preventScroll:true});
    } else if(["review","details"].includes(button.id)) review();
    else if(["close","done"].includes(button.id)) q("dialog").close();
  };
  render();
}
