"use strict";

const HARDCODE_DEV = "http://127.0.0.1:8000";

function normalizeApiBase(v){
  if(!v) return null;
  try{ if(!/^https?:\/\//i.test(v)) return null; new URL(v); }
  catch{ return null; }
  return v.replace(/\/+$/,"");
}
const storedBase = (typeof localStorage!=="undefined") ? localStorage.getItem("apiBase") : null;
const API_BASE = normalizeApiBase(HARDCODE_DEV || window.API_BASE || storedBase) || "http://127.0.0.1:8000";

const API = {
  START : `${API_BASE}/api/run/start`,
  LOGS  : `${API_BASE}/api/run/logs`,
  RESULT: `${API_BASE}/api/run/result`,
  DEMAND: `${API_BASE}/api/run/demand`,
  OUTPUTS_ROOT: `${API_BASE}/outputs`
};

const qs  = (s,root=document)=>root.querySelector(s);
const qsa = (s,root=document)=>root.querySelectorAll(s);
function ts(){ return new Date().toLocaleTimeString([], {hour12:false}); }
function log(msg, cls=""){
  const out = qs("#log"); if(!out) return;
  const div = document.createElement("div");
  div.innerHTML = `<span class="ts">[${ts()}]</span> <span class="${cls}">${msg}</span>`;
  out.appendChild(div);
  out.scrollTop = out.scrollHeight;
}

const panels = { 1:qs("#panel-1"), 2:qs("#panel-2"), 3:qs("#panel-3") };
const steps  = [...qsa(".stepper .step")];

function activateStep(n, smooth=true){
  steps.forEach(s=>{
    s.classList.toggle("active", +s.dataset.step===n);
    if(+s.dataset.step<n) s.classList.add("done"); else s.classList.remove("done");
  });
  Object.values(panels).forEach(p=>p.classList.remove("active"));
  const p = panels[n];
  if(p) {
    p.classList.add("active");
    try{ p.scrollIntoView({behavior: smooth?"smooth":"auto", block:"start"}); }catch(e){}
  }
}
steps.forEach(s=>s.addEventListener("click", e=>{
  e.preventDefault();
  activateStep(+s.dataset.step);
}));

let fileMode = "none";
let folderCSVs = [];

const drop            = qs("#drop");
const csvInput        = qs("#csvInput");
const folderInput     = qs("#folderInput");
const selectionSummary= qs("#selectionSummary");
const previewTable    = qs("#previewTable");
const btnCheckValidate= qs("#btnCheckValidate");
const toStep2         = qs("#toStep2");

const detectedDateCol = qs("#detectedDateCol");
const detectedTargetCol = qs("#detectedTargetCol");
const dateRangeEl     = qs("#dateRange");
const fileCountEl     = qs("#fileCount");

const dqDial    = qs("#dqDial");
const dqMissing = qs("#dqMissing");
const dqOutliers= qs("#dqOutliers");
const dqZeros   = qs("#dqZeros");
const dqDup     = qs("#dqDup");

const hpCustomToggle = qs("#hpCustomToggle");
const hpInputs = ["lookback","units","dropout","lr","batch","epochs","patience"].map(id=>qs("#"+id));
const runIdEl   = qs("#runId");
const runOutChip= qs("#runOut");
const btnRun    = qs("#btnRun");
const btnStop   = qs("#btnStop");
const progBar   = qs("#progBar");
const subPills  = [...qsa(".pill")];

const smapeEl = qs("#smape"); const rmseEl = qs("#rmse");
const maseEl  = qs("#mase");  const r2El   = qs("#r2");
const imgActualHybrid = qs("#imgActualHybrid");
const imgMetricsBar   = qs("#imgMetricsBar");
const btnLoadLatest   = qs("#btnLoadLatest");
const runStatusStrip  = qs("#runStatus");

const demandProductCaption = qs("#demandProductCaption");
const demandNote = qs("#demandNote");
const demandTable = qs("#demandTable");
const demandTableBody = demandTable?.querySelector("tbody");
const btnExportDemand = qs("#btnExportDemand");
const phDemand = qs("#phDemand");
const monthSelectorWrapper = qs("#monthSelectorWrapper");
let monthSelectorDropdown = null;

const demandBarChartCard = qs("#demandBarChartCard");
const barChartContainer = qs("#barChartContainer");
const demandBarChartCanvas = qs("#demandBarChart");
const phBarChart = qs("#phBarChart");
const barChartNote = qs("#barChartNote");

let currentMonth = null;
let availableMonths = [];
let currentDemandData = null;
let demandChart = null;
let monthSelectorInitialized = false;

const lightbox=qs("#lightbox"); const lbImg=qs("#lightboxImg");
const lbCap=qs("#lightboxCap"); const lbClose=lightbox?.querySelector(".close");

function openLightbox(img, caption){
  if(!img?.src) return;
  lbImg.src = img.src; lbImg.alt = img.alt||"";
  lbCap.textContent = caption || img.alt || "";
  lightbox.hidden=false; document.body.style.overflow="hidden";
}
function closeLightbox(){ lightbox.hidden=true; lbImg.src=""; document.body.style.overflow=""; }
lbClose?.addEventListener("click", closeLightbox);
lightbox?.addEventListener("click", e=>{ if(e.target===lightbox) closeLightbox(); });
window.addEventListener("keydown", e=>{ if(e.key==="Escape" && !lightbox?.hidden) closeLightbox(); });
imgActualHybrid?.addEventListener("click", ()=>openLightbox(imgActualHybrid, qs("#capActual")?.textContent));
imgMetricsBar?.addEventListener("click", ()=>openLightbox(imgMetricsBar, qs("#capBar")?.textContent));

function parseCSV(text, maxRows=10){
  const lines = text.replace(/\r/g,"").split("\n").filter(Boolean);
  if(!lines.length) return {headers:[],rows:[]};
  lines[0] = lines[0].replace(/^\uFEFF/,"");
  const headers = lines[0].split(",").map(h=>h.trim());
  const rows    = lines.slice(1, 1+maxRows).map(l=>l.split(","));
  return {headers,rows};
}
function renderPreview(parsed){
  if(!previewTable) return;
  previewTable.innerHTML="";
  const {headers,rows} = parsed;
  if(!headers.length) return;
  const tHead=document.createElement("thead");
  const r=document.createElement("tr");
  headers.forEach(h=>{ const th=document.createElement("th"); th.textContent=h; r.appendChild(th); });
  tHead.appendChild(r);
  const tBody=document.createElement("tbody");
  rows.forEach(row=>{
    const tr=document.createElement("tr");
    headers.forEach((_,i)=>{ const td=document.createElement("td"); td.textContent=row[i]??""; tr.appendChild(td); });
    tBody.appendChild(tr);
  });
  previewTable.append(tHead,tBody);
}
async function readHead(file, maxBytes=512*1024){
  const blob=file.slice(0,maxBytes);
  const buf=await blob.arrayBuffer();
  const text=new TextDecoder("utf-8").decode(buf);
  return text.replace(/\r/g,"").split("\n").filter(Boolean);
}

const REQUIRED_TABLE_HINTS = ["transactions","orders","order_products","products","aisles","departments"];
const REQUIRED_COLS = {
  date: ["date","order_date","ds","timestamp","datetime"],
  order_id: ["order_id","orderid","order id"],
  product_id: ["product_id","productid","product id"],
  aisle_id: ["aisle_id","aisleid","aisle id"],
  department_id: ["department_id","departmentid","department id"],
  quantity: ["quantity","qty","units","sales_units","count","value","amount"]
};
function hasAnyColumn(unionColsLC, candidates){
  const cans = candidates.map(c=>c.toLowerCase());
  for(const c of unionColsLC){ if(cans.includes(c)) return true; if(cans.some(a=>c.includes(a))) return true; }
  return false;
}
function setDial(pct=0){
  const v=Math.max(0,Math.min(100,pct));
  if(dqDial) {
    dqDial.style.background = `conic-gradient(var(--brand) ${v*3.6}deg, rgba(106,166,255,.15) 0)`;
    dqDial.setAttribute("data-pct", `${v}%`);
  }
}
function setDQChips(q){
  if(!q || !q.details) return;
  if(dqMissing) dqMissing.textContent = `Missing dates: ${q.details.missingDates||0}`;
  if(dqZeros) dqZeros.textContent   = `Zeros: ${q.details.zeros||0}`;
  if(dqDup) dqDup.textContent     = `Dup rows: ${q.details.approxDupRows||0}`;
  if(dqOutliers) dqOutliers.textContent= `Outliers: —`;
  if(detectedDateCol) detectedDateCol.textContent  = q.details.dateRange==="—" ? "—" : "date";
  if(detectedTargetCol) detectedTargetCol.textContent= Object.keys(q.details.nonNumericRatio || {}).find(k=>/qty|quantity|units|sales|count|amount/i.test(k)) || "—";
  if(dateRangeEl) dateRangeEl.textContent      = q.details.dateRange;
  if(fileCountEl) fileCountEl.textContent      = String(fileMode==="folder" ? (folderCSVs?.length||0) : (csvInput?.files?.length?1:0));
}
async function checkDataQuality(){
  const q={ tablesFound:new Set(), columnsUnion:new Set(), details:{missingDates:0,zeros:0,approxDupRows:0,nonNumericRatio:{},dateRange:"—"}, issues:[], score:0 };

  let files=[];
  if(fileMode==="folder" && folderCSVs.length) files=[...folderCSVs];
  else if(csvInput?.files?.length) files=[csvInput.files[0]];
  if(!files.length){ q.issues.push("No CSVs selected."); return q; }

  files.sort((a,b)=>{ const sc=f=>REQUIRED_TABLE_HINTS.some(h=>(f.name.toLowerCase().includes(h)||(f.webkitRelativePath||"").toLowerCase().includes(h)))?1:0; return sc(b)-sc(a); });

  const nameList=files.map(f=>(f.webkitRelativePath||f.name).toLowerCase());
  REQUIRED_TABLE_HINTS.forEach(h=>{ if(nameList.some(n=>n.includes(h))) q.tablesFound.add(h); });

  let dMin=null, dMax=null;
  const unionColsLC=new Set();

  for(const file of files.slice(0,12)){
    const head=await readHead(file);
    if(!head.length) continue;
    const headers=(head[0]||"").replace(/^\uFEFF/,"").split(",").map(h=>h.trim());
    const headersLC=headers.map(h=>h.toLowerCase());
    headers.forEach(h=>{ q.columnsUnion.add(h); unionColsLC.add(h.toLowerCase()); });

    const counts={}; headersLC.forEach(h=>counts[h]=(counts[h]||0)+1);
    if(Object.values(counts).some(v=>v>1)) q.issues.push(`Duplicate headers in ${file.name}`);

    const dIdx=headersLC.findIndex(h=>REQUIRED_COLS.date.some(c=>h.includes(c)));
    if(dIdx>=0){
      const dates=[];
      for(let r=1;r<Math.min(150,head.length);r++){
        const cols=(head[r]||"").split(",");
        const v=cols[dIdx]; if(!v) continue;
        const d=new Date(v); if(!isNaN(+d)) dates.push(d);
      }
      if(dates.length){
        dates.sort((a,b)=>a-b);
        dMin = dMin ? (dates[0]<dMin?dates[0]:dMin) : dates[0];
        dMax = dMax ? (dates.at(-1)>dMax?dates.at(-1):dMax) : dates.at(-1);
        const exp=Math.max(1, Math.round((dates.at(-1)-dates[0])/(1000*3600*24))+1);
        const uniq=new Set(dates.map(d=>d.toISOString().slice(0,10))).size;
        if(exp>uniq) q.details.missingDates += (exp-uniq);
      }
    }

    headersLC.forEach((h,idx)=>{
      if(!/qty|quantity|units|sales|count|value|amount/.test(h)) return;
      let seen=0, non=0, zeros=0;
      for(let r=1;r<Math.min(150,head.length);r++){
        const v=(head[r]||"").split(",")[idx]; if(v==null||v==="") continue; seen++;
        const n=Number(v); if(!Number.isFinite(n)) non++; else if(n===0) zeros++;
      }
      if(seen>0){ q.details.nonNumericRatio[h]=non/seen; q.details.zeros+=zeros; }
    });

    const s=new Set(); for(let r=1;r<head.length;r++){ const line=head[r]; if(s.has(line)) q.details.approxDupRows++; else s.add(line); }
  }

  q.details.dateRange = (dMin&&dMax) ? `${new Date(dMin).toISOString().slice(0,10)} → ${new Date(dMax).toISOString().slice(0,10)}` : "—";

  const missingCols=[];
  for(const [k,alts] of Object.entries(REQUIRED_COLS)){
    if(!hasAnyColumn(unionColsLC, alts)) missingCols.push(k);
  }
  if(missingCols.length) q.issues.push(`Missing required columns (union across files): ${missingCols.join(", ")}`);

  const missTabs = REQUIRED_TABLE_HINTS.filter(h=>!q.tablesFound.has(h));
  if(fileMode==="folder" && missTabs.length) q.issues.push(`Folder may be incomplete: missing tables like ${missTabs.join(", ")}.`);

  let score=100;
  score -= Math.min(40, missingCols.length*8);
  score -= Math.min(20, missTabs.length*5);
  score -= Math.min(20, q.details.missingDates * 0.2);
  const worstNN = Math.max(0, ...Object.values(q.details.nonNumericRatio || {}));
  score -= Math.min(15, worstNN*40);
  score -= Math.min(5, Math.log10(1+q.details.approxDupRows)*5);
  q.score = Math.max(0, Math.round(score));

  return q;
}

if(drop){
  drop.addEventListener("dragover",e=>{ e.preventDefault(); drop.classList.add("drag"); });
  drop.addEventListener("dragleave",()=>drop.classList.remove("drag"));
  drop.addEventListener("drop", async (e)=>{
    e.preventDefault(); drop.classList.remove("drag");
    const csvs=[...e.dataTransfer.files].filter(f=>f.name.toLowerCase().endsWith(".csv"));
    if(!csvs.length){ log("No CSVs dropped.","warn"); return; }
    if(csvs.length>1){
      fileMode="folder"; folderCSVs=csvs;
      selectionSummary.textContent=`${csvs.length} CSV(s) selected`;
      const head=await readHead(csvs[0]); renderPreview(parseCSV(head.slice(0,30).join("\n")));
    }else{
      fileMode="file";
      const dt = new DataTransfer();
      csvs.forEach(f=>dt.items.add(f));
      if(csvInput) csvInput.files = dt.files;
      selectionSummary.textContent=csvs[0].name;
      const head=await readHead(csvs[0]); renderPreview(parseCSV(head.slice(0,30).join("\n")));
    }
    if(btnCheckValidate) btnCheckValidate.disabled=false;
    if(toStep2) toStep2.disabled=false;
    log(`${csvs.length} CSV(s) selected.`,"ok");
  });
}
csvInput?.addEventListener("change", async ()=>{
  const f=csvInput.files?.[0]; if(!f) return;
  fileMode="file"; selectionSummary.textContent=f.name;
  const head=await readHead(f); renderPreview(parseCSV(head.slice(0,30).join("\n")));
  if(btnCheckValidate) btnCheckValidate.disabled=false;
  if(toStep2) toStep2.disabled=false;
  log(`CSV loaded: ${f.name}`,"ok");
});
folderInput?.addEventListener("change", async ()=>{
  folderCSVs=[...folderInput.files].filter(f=>f.name.toLowerCase().endsWith(".csv"));
  if(!folderCSVs.length){ log("No CSV files found in folder.","warn"); return; }
  fileMode="folder"; selectionSummary.textContent=`${folderCSVs.length} CSV(s) selected`;
  const head=await readHead(folderCSVs[0]); renderPreview(parseCSV(head.slice(0,30).join("\n")));
  if(btnCheckValidate) btnCheckValidate.disabled=false;
  if(toStep2) toStep2.disabled=false;
  log(`Folder selected → ${folderCSVs.length} CSV(s)`,"ok");
});

btnCheckValidate?.addEventListener("click", async ()=>{
  btnCheckValidate.disabled=true;
  try{
    log("Checking data quality…");
    const q=await checkDataQuality();
    setDQChips(q); setDial(q.score);
    const sev = q.score>=85 ? "ok" : (q.score>=60?"warn":"err");
    const msg = q.issues[0] || (q.score>=85 ? "Data looks healthy!" : "Data has issues but server will clean it.");
    log(`${msg} (quality ${q.score}%)`, sev);

    if (q.score < 85 && q.score >= 30) {
      log("✓ Server preprocessing will automatically clean: invalid dates, quantities, duplicates, outliers, ERROR values", "ok");
    } else if (q.score < 30) {
      log("⚠ Data quality is very low - preprocessing may fail. Please review your CSV file.", "warn");
    }

  }catch(err){
    console.error(err); log("Data check failed unexpectedly.","err");
  }finally{ btnCheckValidate.disabled=false; }
});

toStep2?.addEventListener("click", ()=>activateStep(2));

function setHpDisabled(disabled){
  hpInputs.forEach(inp=>{
    if(!inp) return;
    inp.disabled = disabled;
    inp.readOnly = disabled;
    const p = inp.closest("div");
    if(p) p.classList.toggle("muted", disabled);
  });
}
setHpDisabled(true);
hpCustomToggle?.addEventListener("change", ()=> setHpDisabled(!hpCustomToggle.checked));

function setMetrics(m){
  const fmt = v => (typeof v==="number" ? (Math.abs(v)<1 && v!==0 ? v.toFixed(3) : v.toFixed(3)) : "—");
  if(smapeEl) smapeEl.textContent = (m?.smape!=null) ? `${fmt(m.smape)} %` : "—";
  if(rmseEl)  rmseEl.textContent  = (m?.rmse !=null) ? `${fmt(m.rmse)}`   : "—";
  if(maseEl)  maseEl.textContent = (m?.mase !=null) ? fmt(m.mase) : "—";
  if(r2El)    r2El.textContent   = (m?.r2   !=null) ? fmt(m.r2)   : "—";
}
function clearMetrics(){ setMetrics({smape:null, rmse:null, mase:null, r2:null}); }

function showFigError(imgEl,msg){
  if(!imgEl) return;
  const card=imgEl.closest(".fig");
  let ph = card ? card.querySelector(".placeholder") : null;
  if(!ph && card){ ph=document.createElement("div"); ph.className="placeholder"; card.appendChild(ph); }
  if(ph){ ph.textContent=msg; }
  imgEl.src="";
  imgEl.hidden=true;
}
function clearFigError(imgEl){
  if(!imgEl) return;
  const card=imgEl.closest(".fig");
  const ph=card ? card.querySelector(".placeholder") : null;
  if(ph) ph.remove();
  imgEl.hidden=false;
}

async function loadItemDemand(run_id, month = null) {
    if (!demandTableBody) return;
    
    demandTableBody.innerHTML = "";
    if (phDemand) phDemand.hidden = true;
    if (phBarChart) phBarChart.hidden = true;
    if (btnExportDemand) btnExportDemand.disabled = true;
    
    if (demandChart) {
        demandChart.destroy();
        demandChart = null;
    }
    
    try {
        log("Loading monthly product-level demand predictions (purchased items only)...");
        
        let url = `${API.DEMAND}?run_id=${encodeURIComponent(run_id)}`;
        if (month) {
            url += `&month=${encodeURIComponent(month)}`;
        }
        
        const response = await fetch(url, { cache: "no-store" });
        
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.error || `HTTP ${response.status}`);
        }
        
        const data = await response.json();
        currentDemandData = data;
        
        if (data.available_months) {
            availableMonths = data.available_months;
            currentMonth = data.selected_month;
        }
        
        if (!monthSelectorInitialized) {
            setupMonthSelector(run_id);
            monthSelectorInitialized = true;
        } else {
            updateMonthSelector();
        }
        
        if (data.data_type === "monthly_product_level" && data.products && data.products.length > 0) {
            displayMonthlyProductTable(data);
            displayMonthlyProductBarChart(data);
            if (btnExportDemand) btnExportDemand.disabled = false;
            log(`Loaded ${data.products.length} products purchased in ${data.selected_month}.`, "ok");
        } else {
            if (phDemand) {
                phDemand.textContent = "No product-level predictions available.";
                phDemand.hidden = false;
            }
            if (phBarChart) {
                phBarChart.textContent = "No data available for chart.";
                phBarChart.hidden = false;
            }
            log("No product predictions found.", "warn");
            return;
        }
        
    } catch (error) {
        console.error("Failed to load demand:", error);
        if (phDemand) {
            phDemand.textContent = `Failed to load demand data: ${error.message}`;
            phDemand.hidden = false;
        }
        if (phBarChart) {
            phBarChart.textContent = `Failed to load chart data: ${error.message}`;
            phBarChart.hidden = false;
        }
        log(`Failed to load demand: ${error.message}`, "err");
    }
}

function setupMonthSelector(run_id) {
    if (!monthSelectorWrapper) {
        console.error("Month selector wrapper not found");
        return;
    }
    
    monthSelectorDropdown = qs("#monthSelector");
    
    if (!monthSelectorDropdown) {
        console.error("Month selector dropdown not found");
        return;
    }
    
    monthSelectorWrapper.style.display = 'flex';
    
    updateMonthSelector();
    
    monthSelectorDropdown.addEventListener('change', (e) => {
        loadItemDemand(run_id, e.target.value);
    });
}

function updateMonthSelector() {
    if (!monthSelectorDropdown) {
        monthSelectorDropdown = qs("#monthSelector");
    }
    
    if (!monthSelectorDropdown || availableMonths.length === 0) {
        return;
    }
    
    monthSelectorDropdown.innerHTML = '';
    
    availableMonths.forEach(month => {
        const option = document.createElement('option');
        option.value = month;
        option.textContent = formatMonthDisplay(month);
        if (month === currentMonth) {
            option.selected = true;
        }
        monthSelectorDropdown.appendChild(option);
    });
}

function formatMonthDisplay(monthStr) {
    const [year, month] = monthStr.split('-');
    const date = new Date(parseInt(year), parseInt(month) - 1);
    return date.toLocaleDateString('en-US', { year: 'numeric', month: 'long' });
}

function displayMonthlyProductTable(data) {
    if (!demandTableBody) return;
    
    const totalProducts = data.products.length;
    
    if (demandProductCaption) {
        demandProductCaption.textContent = `Products Purchased in ${formatMonthDisplay(data.selected_month)}`;
    }
    
    if (demandNote && data.month_info) {
        demandNote.innerHTML = `
            <strong>${totalProducts.toLocaleString()} products</strong> • 
            ${data.month_info.days} days • 
            Predicted Total: <strong>${data.month_info.total_predicted.toLocaleString()}</strong> units • 
            Actual Total: <strong>${data.month_info.total_actual.toLocaleString()}</strong> units
        `;
    }
    
    demandTableBody.innerHTML = "";
    
    data.products.forEach((product, index) => {
        const tr = document.createElement("tr");
        
        const tdRank = document.createElement("td");
        tdRank.textContent = (index + 1).toString();
        tdRank.style.cssText = "text-align: center; font-weight: 600; font-size: 13px;";
        tdRank.style.color = index < 3 ? "#6aa6ff" : index < 10 ? "#8ab4f8" : "#667890";
        tr.appendChild(tdRank);
        
        const tdName = document.createElement("td");
        tdName.textContent = product.product_name;
        tdName.style.fontWeight = "500";
        tr.appendChild(tdName);
        
        const tdId = document.createElement("td");
        tdId.textContent = product.product_id;
        tdId.className = "val";
        tdId.style.cssText = "font-weight: 600; font-family: ui-monospace, monospace; text-align: center; color: #8899aa;";
        tr.appendChild(tdId);
        
        const tdPred = document.createElement("td");
        tdPred.className = "val";
        tdPred.textContent = Math.round(product.predicted_quantity).toLocaleString();
        tdPred.style.textAlign = "center";
        tdPred.style.fontWeight = "700";
        tdPred.style.fontSize = "15px";
        tdPred.style.color = "#6aa6ff";
        tr.appendChild(tdPred);
        
        demandTableBody.appendChild(tr);
    });
    
    console.log(`✓ Displayed ${totalProducts} products in scrollable table`);
}

function displayMonthlyProductBarChart(data) {
    if (!demandBarChartCanvas) return;
    
    const top10 = data.products.slice(0, 10);
    
    if (barChartNote && data.month_info) {
        barChartNote.textContent = `Top 10 Products for ${formatMonthDisplay(data.selected_month)} (${data.products.length} products purchased this month)`;
    }
    
    const labels = top10.map((p, i) => {
        const name = p.product_name.length > 25 ? p.product_name.substring(0, 22) + '...' : p.product_name;
        return `${i + 1}. ${name}`;
    });
    const predictedData = top10.map(p => Math.round(p.predicted_quantity));
    
    if (demandChart) {
        demandChart.destroy();
    }
    
    const ctx = demandBarChartCanvas.getContext('2d');
    demandChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Predicted Sales',
                    data: predictedData,
                    backgroundColor: 'rgba(106, 166, 255, 0.85)',
                    borderColor: 'rgba(106, 166, 255, 1)',
                    borderWidth: 2,
                    borderRadius: 4,
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: true,
                    position: 'top',
                    labels: {
                        boxWidth: 15,
                        font: { size: 12, weight: '600' },
                        padding: 12
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(0, 0, 0, 0.8)',
                    padding: 12,
                    titleFont: { size: 13, weight: '600' },
                    bodyFont: { size: 12 },
                    callbacks: {
                        label: function(context) {
                            return `Predicted: ${context.parsed.y.toLocaleString()} units`;
                        }
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Predicted Quantity (units)',
                        font: { size: 13, weight: '600' }
                    },
                    ticks: {
                        callback: function(value) {
                            return value.toLocaleString();
                        },
                        font: { size: 11 }
                    },
                    grid: {
                        color: 'rgba(0, 0, 0, 0.05)'
                    }
                },
                x: {
                    ticks: {
                        font: { size: 10 },
                        maxRotation: 45,
                        minRotation: 45
                    },
                    grid: {
                        display: false
                    }
                }
            }
        }
    });
    
    if (phBarChart) phBarChart.hidden = true;
    if (barChartContainer) barChartContainer.hidden = false;
}

btnExportDemand?.addEventListener("click", () => {
    if (!currentDemandData || !currentDemandData.products) {
        log("No demand data to export", "warn");
        return;
    }
    
    const month = currentDemandData.selected_month || 'unknown';
    const csvRows = [];
    
    csvRows.push(["Rank", "Product ID", "Product Name", "Predicted Quantity", "Actual Quantity", "Proportion %"].join(","));
    
    currentDemandData.products.forEach(p => {
        csvRows.push([
            p.rank,
            p.product_id,
            `"${p.product_name.replace(/"/g, '""')}"`,
            Math.round(p.predicted_quantity),
            Math.round(p.actual_quantity),
            p.proportion
        ].join(","));
    });
    
    const csvContent = csvRows.join("\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const link = document.createElement("a");
    const url = URL.createObjectURL(blob);
    link.setAttribute("href", url);
    link.setAttribute("download", `product_demand_${month}_${currentDemandData.run_id}.csv`);
    link.style.visibility = "hidden";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    
    log(`Exported ${currentDemandData.products.length} products to CSV`, "ok");
});


let abortLive;
let currentRunId = null;

btnStop?.addEventListener("click", async () => {
  if (abortLive) {
    abortLive.abort();
  }
  if (currentRunId) {
    try {
      const stopResp = await fetch(`${API_BASE}/api/run/stop`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_id: currentRunId })
      });
      if (stopResp.ok) {
        log("Stop signal sent to server.", "warn");
      } else {
        log(`Stop failed: Server responded ${stopResp.status}`, "err");
      }
    } catch (e) {
      log(`Stop signal failed: ${e.message}`, "err");
    }
  } else {
    log("Nothing to stop.", "info");
  }
});

btnRun?.addEventListener("click", (event) => {
  event.preventDefault();
  runLive().catch(e=>{ console.error(e); log(`LIVE error: ${e.message}`,"err"); });
});

function collectRunConfig(){
  const gv=id=>qs("#"+id)?.value;
  return {
    csv_path: null,
    seasonal_period:+gv("seasonal")||7,
    arima_mode: "sarima",
    hybrid_mode: gv("hybridMode")||"additive",
    seed:+gv("seed")||1337,
    lookback:+gv("lookback")||56,
    units:+gv("units")||256,
    dropout:parseFloat(gv("dropout")||"0.285737416999393"),
    learning_rate:parseFloat(gv("lr")||"0.00048626137674262195"),
    batch_size:+gv("batch")||64,
    epochs:+gv("epochs")||23,
    patience:+gv("patience")||15,
  };
}

function resetSubsteps(){ subPills.forEach(p=>p.classList.remove("done")); if(progBar) progBar.style.width="0%"; }
function markStage(key,pct){ const pill=qs(`.pill[data-sub="${key}"]`); if(pill) pill.classList.add("done"); const cur=parseInt((progBar?.style.width||"0").replace("%",""))||0; if(progBar) progBar.style.width=`${Math.max(cur,pct)}%`; }

function extractMetrics(anyObj){
  if(!anyObj || typeof anyObj!=="object") return null;
  if(anyObj.raw) anyObj = anyObj.raw;
  else if(anyObj.display) anyObj = anyObj.display;
  const lower = Object.fromEntries(Object.entries(anyObj).map(([k,v])=>[k.toLowerCase(), v]));
  const parse = v => {
    if(v == null) return null;
    if(typeof v === "number") return v;
    if(typeof v === "string") {
      const cleaned = v.replace("%","").replace(/[^\d\.\-eE+]/g,"").trim();
      const n = Number(cleaned);
      return Number.isFinite(n) ? n : null;
    }
    return null;
  };
  const smape = parse(lower.smape || lower["smap e"] || lower["s mape"] || lower["smape"]);
  const rmse  = parse(lower.rmse || lower["rmse"]);
  const mase  = parse(lower.mase || lower["mase"]);
  const r2    = parse(lower.r2 || lower["r2"]);
  return (smape!=null||rmse!=null||mase!=null||r2!=null) ? {smape,rmse,mase,r2} : null;
}

async function resolveRunFromResult(data){
  try {
    const txt = await fetchText(`${API.OUTPUTS_ROOT}/latest`);
    if(txt){
      const raw = txt.trim();
      const segs = raw.split(/[\\/]/).filter(Boolean);
      const last = segs.length ? segs[segs.length-1] : raw;
      if(last) return `${API.OUTPUTS_ROOT}/${last}`;
    }
  } catch(e){}
  if(data?.run_dir){
    const s = String(data.run_dir);
    const idx = s.toLowerCase().lastIndexOf("outputs");
    if(idx >= 0){
      let after = s.slice(idx + "outputs".length).replace(/\\/g, "/").replace(/^\/+/,"");
      if(after) return `${API.OUTPUTS_ROOT}/${after}`;
    }
    const m = s.match(/(run[_-]\d{6,}_\d{6,})/i);
    if(m) return `${API.OUTPUTS_ROOT}/${m[1]}`;
  }
  return API.OUTPUTS_ROOT;
}

function normalizeRemotePath(u){
  if(!u) return "";
  if(/^https?:\/\//i.test(u)) return u;
  const winMatch = u.match(/outputs[\\/](.+)/i);
  if(winMatch && winMatch[1]) {
    return `${API.OUTPUTS_ROOT}/${winMatch[1].replace(/\\/g,"/")}`;
  }
  return `${API.OUTPUTS_ROOT}/${u.replace(/^\/+/,"")}`;
}

async function runLive(){
  setRunStatus(null);
  if(imgActualHybrid) showFigError(imgActualHybrid,"Awaiting evaluation…");
  if(imgMetricsBar) showFigError(imgMetricsBar,"Awaiting evaluation…");
  clearMetrics();
  resetSubsteps(); if(progBar) progBar.style.width="2%";

  const cfg = collectRunConfig();
  const fd = new FormData();
  fd.append("config", JSON.stringify(cfg));

  if(fileMode==="file" && csvInput?.files?.length){
    fd.append("csv", csvInput.files[0], csvInput.files[0].name);
  }else if(fileMode==="folder" && folderInput?.files?.length){
    for (const file of folderInput.files) {
      fd.append("csv", file, file.name);
    }
  }

  abortLive = new AbortController();
  let resp;
  try {
    log(`LIVE: starting run… (${API.START})`);
    resp = await fetch(API.START, { method: "POST", body: fd, signal: abortLive.signal });
  } catch (e) {
    if (e.name === "AbortError") {
      log("LIVE: request aborted.", "warn");
      currentRunId = null;
      return;
    }
    log(`LIVE error: ${e.message}`, "err");
    currentRunId = null;
    return;
  }
  if (!resp.ok) {
    log(`LIVE error: HTTP ${resp.status} on /run/start`, "err");
    currentRunId = null;
    return;
  }

  const startPayload = await resp.json();
  const run_id = startPayload.run_id;
  currentRunId = run_id;
  const initial_run_dir = startPayload.run_dir || "—";
  if(runIdEl) runIdEl.textContent = run_id || "—";
  if(runOutChip) runOutChip.textContent = initial_run_dir;

  let done = false;
  const urlLogs = `${API.LOGS}?run_id=${encodeURIComponent(currentRunId)}`;
  const sse = new EventSource(urlLogs);
  sse.onmessage = (ev) => {
    if (abortLive?.signal.aborted) {
      sse.close();
      return;
    }
    const line = ev.data || "";
    log(line);
    if (/prep|parsing/i.test(line)) markStage("prep", 10);
    if (/STL|decomposition/i.test(line)) markStage("stl", 25);
    if (/stationarity|ADF|KPSS/i.test(line)) markStage("stat", 40);
    if (/ARIMA|SARIMA|grid|AIC/i.test(line)) markStage("arima", 65);
    if (/LSTM|residual/i.test(line)) markStage("lstm", 85);
    if (/done/i.test(line)) {
      markStage("eval", 100);
      done = true;
      sse.close();
    }
  };
  sse.onerror = () => {
    if (abortLive?.signal.aborted) {
      log("Log stream aborted.", "warn");
    }
    sse.close();
  };

  const started = Date.now(), MAX = 20 * 60 * 1000;
  while (!done && (Date.now() - started < MAX)) {
    if (abortLive?.signal.aborted) {
      log("Run aborted during polling.", "warn");
      sse.close();
      currentRunId = null;
      return;
    }
    await new Promise(r => setTimeout(r, 500));
  }
  sse.close();

  const r = await fetch(`${API.RESULT}?run_id=${encodeURIComponent(run_id)}`);
  if(!r.ok){ log(`Could not fetch results (HTTP ${r.status}).`,"err"); return; }
  const data = await r.json();

  const runRoot = await resolveRunFromResult(data);
  if(runOutChip) runOutChip.textContent = runRoot || data.run_dir || initial_run_dir;

  let manifest = null;
  try {
    manifest = await fetchJSON(`${runRoot}/run_manifest.json`);
  } catch (e) {
    manifest = null;
  }

  let metricsObj = null;
  let figsObj = null;
  if (manifest && manifest.status === "success" && manifest.stages?.metrics === "done") {
    const metricsPath = manifest.paths?.metrics || "06_metrics/metrics.json";
    const metricsResp = await fetchJSON(`${runRoot}/${metricsPath}`);
    const em = metricsResp?.metrics || metricsResp || null;
    metricsObj = em ? extractMetrics(em) : null;

    const figsRoot = manifest.paths?.figures || "08_figures";
    let figActual = null, figBar = null;
    const idx = await fetchJSON(`${runRoot}/${figsRoot}/figures_for_ui.json`);
    if (idx?.figures_for_ui?.length) {
      const pick = (regex) => {
        const rel = idx.figures_for_ui.find(s => regex.test(s));
        return rel ? `${runRoot}/${rel.replace(/\\/g,'/')}` : null;
      };
      figActual = pick(/actual.*vs.*pred/i);
      figBar    = pick(/dow.*mean|bar/i);
    }
    async function firstHeadOK(urls){
      for(const u of urls){ if(await headOK(u)) return u; }
      return null;
    }
    if(!figActual){
      figActual = await firstHeadOK([
        `${runRoot}/${figsRoot}/actual_vs_hybrid.png`,
        `${runRoot}/${figsRoot}/06_test_actual_vs_pred.png`,
        `${runRoot}/${figsRoot}/11_test_actual_vs_pred.png`,
      ]);
    }
    if(!figBar){
      figBar = await firstHeadOK([
        `${runRoot}/${figsRoot}/metric_bars.png`,
        `${runRoot}/${figsRoot}/12_dow_mean_actual_vs_pred.png`,
      ]);
    }
    figsObj = { actual_vs_hybrid: figActual, metrics_bar: figBar };
  }

  if(!metricsObj) metricsObj = extractMetrics(data.metrics);
  if(!figsObj) {
    figsObj = {};
    if(data.figures) {
      figsObj.actual_vs_hybrid = data.figures.actual_vs_hybrid || null;
      figsObj.metrics_bar = data.figures.metrics_bar || null;
    }
  }

  if(!metricsObj){
    setRunStatus("No metrics available; cannot render images.", "err");
    if(imgActualHybrid) showFigError(imgActualHybrid,"No metrics available; cannot render images.");
    if(imgMetricsBar) showFigError(imgMetricsBar,"No metrics available; cannot render images.");
  } else {
    setRunStatus(null);
    setMetrics(metricsObj);
    if(figsObj.actual_vs_hybrid){ clearFigError(imgActualHybrid); imgActualHybrid.src = normalizeRemotePath(figsObj.actual_vs_hybrid); }
    else { if(imgActualHybrid) showFigError(imgActualHybrid,"No figure available."); }
    if(figsObj.metrics_bar){ clearFigError(imgMetricsBar); imgMetricsBar.src = normalizeRemotePath(figsObj.metrics_bar); }
    else { if(imgMetricsBar) showFigError(imgMetricsBar,"No figure available."); }
  }

  activateStep(3);
  log("Run complete. Results loaded.", "ok");
  
  if (run_id) {
    await new Promise(r => setTimeout(r, 1000));
    await loadItemDemand(run_id);
  }
  
  currentRunId = null;
}

btnLoadLatest?.addEventListener("click", ()=>loadLatest().catch(e=>{ console.error(e); setRunStatus(e.message,"err"); }));

function setRunStatus(text, kind="neutral"){
  if(!runStatusStrip) return;
  if(!text){ runStatusStrip.hidden = true; return; }
  runStatusStrip.textContent = text;
  runStatusStrip.hidden = false;
  runStatusStrip.classList.remove("ok","err","neutral");
  runStatusStrip.classList.add(kind);
}

async function loadLatest(){
  activateStep(3);
  clearMetrics();
  if(imgActualHybrid) showFigError(imgActualHybrid,"Loading latest run…");
  if(imgMetricsBar) showFigError(imgMetricsBar,"Loading latest run…");
  setRunStatus("Loading latest run…","neutral");

  const latestURL = `${API.OUTPUTS_ROOT}/latest`;
  const txt = await fetchText(latestURL);
  if(!txt) throw new Error("Could not read outputs/latest.");
  const runDirRel = txt.trim().replace(/^\.*\/*/,"");
  const runRoot   = `${API.OUTPUTS_ROOT}/${runDirRel.split(/[\\/]/).pop()}`;

  const manifestURL = `${runRoot}/run_manifest.json`;
  const manifest = await fetchJSON(manifestURL);
  if(!manifest) throw new Error("Could not read run_manifest.json.");

  if(runIdEl)   runIdEl.textContent   = manifest.run_id || runDirRel || "—";
  if(runOutChip)runOutChip.textContent= `${runRoot}`;

  const statusOk = (manifest.status==="success");
  const metricsDone = (manifest.stages?.metrics==="done");

  if(!statusOk || !metricsDone){
    setRunStatus("Run incomplete – metrics unavailable. No images will be shown.", "err");
    if(imgActualHybrid) showFigError(imgActualHybrid,"No metrics found – cannot generate images.");
    if(imgMetricsBar) showFigError(imgMetricsBar,"No metrics found – cannot generate images.");
    return;
  }

  const metricsPath = manifest.paths?.metrics || "06_metrics/metrics.json";
  const m = await fetchJSON(`${runRoot}/${metricsPath}`);
  const em = m?.metrics || m;
  const parsed = extractMetrics(em);
  if(!parsed){
    setRunStatus("Metrics file missing or invalid – cannot render images.", "err");
    if(imgActualHybrid) showFigError(imgActualHybrid,"No metrics found – cannot generate images.");
    if(imgMetricsBar) showFigError(imgMetricsBar,"No metrics found – cannot generate images.");
    return;
  }
  setRunStatus(null);
  setMetrics(parsed);

  const figsRoot = manifest.paths?.figures || "08_figures";
  let figActual = null, figBar = null;
  const idx = await fetchJSON(`${runRoot}/${figsRoot}/figures_for_ui.json`);
  if(idx?.figures_for_ui?.length){
    const pick = (regex) => {
      const rel = idx.figures_for_ui.find(s => regex.test(s));
      return rel ? `${runRoot}/${rel}` : null;
    };
    figActual = pick(/actual.*vs.*pred/i);
    figBar    = pick(/dow.*mean|bar/i);
  }

  async function firstHeadOK(urls){
    for(const u of urls){ if(await headOK(u)) return u; }
    return null;
  }
  if(!figActual){
    figActual = await firstHeadOK([
      `${runRoot}/${figsRoot}/actual_vs_hybrid.png`,
      `${runRoot}/${figsRoot}/06_test_actual_vs_pred.png`,
      `${runRoot}/${figsRoot}/11_test_actual_vs_pred.png`,
    ]);
  }
  if(!figBar){
    figBar = await firstHeadOK([
      `${runRoot}/${figsRoot}/metric_bars.png`,
      `${runRoot}/${figsRoot}/12_dow_mean_actual_vs_pred.png`,
    ]);
  }

  if(figActual){ clearFigError(imgActualHybrid); imgActualHybrid.src = figActual; }
  else          { if(imgActualHybrid) showFigError(imgActualHybrid,"No figure available."); }

  if(figBar){    clearFigError(imgMetricsBar); imgMetricsBar.src = figBar; }
  else          { if(imgMetricsBar) showFigError(imgMetricsBar,"No figure available."); }
  
  const runId = manifest.run_id || runDirRel;
  if (runId) {
    await loadItemDemand(runId);
  }
}

async function fetchText(url){
  try{
    const r = await fetch(url, {cache:"no-store"});
    if(!r.ok) return null;
    return await r.text();
  }catch{ return null; }
}
async function fetchJSON(url){
  try{
    const r = await fetch(url, {cache:"no-store"});
    if(!r.ok) return null;
    return await r.json();
  }catch{ return null; }
}
async function headOK(url){
  try{
    const r = await fetch(url, { method:"HEAD", cache:"no-store" });
    return r.ok;
  }catch{ return false; }
}
