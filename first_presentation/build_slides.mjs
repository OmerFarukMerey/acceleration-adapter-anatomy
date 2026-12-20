// Run with build_slides.py. The existing slide master and the course typography
// are reused. A clean build from the script and the saved data is also possible.
import fs from "node:fs/promises";
import {existsSync} from "node:fs";
import path from "node:path";
import {FileBlob, Presentation, PresentationFile} from "@oai/artifact-tool";

const [here, template, output] = process.argv.slice(2);
const read = f => fs.readFile(path.join(here, f), "utf8");
const study = async id => JSON.parse(await read("../results/study/" + id + ".json"));
const held = await study("s45_heldout");
const controls = await study("s40_caption_means");
const distances = await study("s59_readings");
const swap = await study("s57_resample");
const nonphoto = await study("s45_nonphoto");
const gen = (await study("s47_geneval")).arms;
const sd3 = await study("s20_sd3split");
const sd35 = (await study("s20_sd35_quality")).arms;
const names = {lcm:"LCM-LoRA", tcd:"TCD", pcm:"PCM", hyper4:"Hyper-SD", flash:"Flash Diffusion"};
const hosts = Object.keys(names);
const format = n => (n < 0 ? "−" : "+") + Math.abs(n).toFixed(3);
const pc = n => Math.round(100*n) + "%";
const range = values => Math.round(100*Math.min(...values)) + "–" + pc(Math.max(...values));
const key = (h, arm) => held.methods[h].forms[arm];
const results = hosts.map(h => key(h,"const2").pick_minus_full);
const count = (fn) => hosts.filter(fn).length;
const pass = q => count(h => q.methods[h].forms.const2.pick_minus_full["within_0.1"]);
const stepX = form => (sd35["stepx4_"+form].pick - sd35.stepx4_none.pick) / (sd35.stepx4_full.pick - sd35.stepx4_none.pick);
const script = (await read("script.md")).split(/^## Slide /m).slice(1).map((section,i)=>{
    const [heading,...body] = section.trim().split("\n");
    const match = heading.match(/^(\d+) · (.+) \((\d+:\d\d)–(\d+:\d\d)\)$/u);
    if (!match || +match[1] !== i+1) throw Error("Invalid script section " + heading);
    return {title:match[2], time: match[3]+"–"+match[4], body:body.join("\n").trim().replaceAll("*","")};
});
if (script.length !== 16 || held.n_captions !== 5000 || pass(held) !== 4 ||
    controls.n_captions !== 1000 || nonphoto.n_captions !== 800 || gen.lcm_full.prompts !== 553)
    throw Error("The talk needs review against the script and the December experiment tables.");

const deck = existsSync(template)
    ? await PresentationFile.importPptx(await FileBlob.load(template))
    : Presentation.create({slideSize:{width:12191695/9525, height:720}});
const original = (await deck.inspect({select:"$.slides[*]",include:["index","elements.id","elements.name","elements.kind"]})).records;
const blanks = deck.layouts.items.find(l=>l.name === "Blank");
const headers = new Map();
// Retain the source's recurring title, section and page objects on its blank layouts.
// Old body objects refer to pilot studies, so replace those as a group.
for (const row of original) {
    const remove = [];
    for (const e of row.elements) {
        if (row.index > 0 && row.index < 14 && ["Kicker","Title","Slide number"].includes(e.name))
            headers.set(row.index+1+"."+e.name,deck.resolve(e.id));
        else remove.push(e.id);
    }
    if (remove.length) deck.delete(remove);
}
while (deck.slides.items.length < script.length) {
    const page = deck.slides.add();
    if (blanks) page.setLayout(blanks);
}
if (deck.slides.items.length !== script.length) throw Error("Unexpected template slide count");

const ink="#17202E", white="#FFFFFF", blue="#2D6CDF", orange="#E4572E", rust="#B63616";
const grey="#505D70", pale="#C9D3E1", tint="#F1F4F8", coral="#FF9A77";
const body="Arial", head="Georgia";
const box=(left,top,width,height)=>({left,top,width,height});
const noLine={fill:"none",style:"solid",width:0};
const slide = n => deck.slides.items[n-1];
function text(n,name,content,x,y,w,h,size,opts={}) {
    const {bold=false, color=ink, font=body, align="left", anchor="middle", wrap="square"}=opts;
    const position=box(x,y,w,h);
    const el=headers.get(n+"."+name) || slide(n).shapes.add({name,geometry:"textbox",position,fill:"none",line:noLine});
    el.position=position;
    el.text=content;
    el.text.style={typeface:font,fontSize:size,bold,color,alignment:align,verticalAlignment:anchor,autoFit:"none",wrap,insets:0};
    return el;
}
function section(n,label,references) {
    const dark=n===1 || n===15;
    const s=slide(n);
    s.background.fill=dark?ink:white;
    const item=script[n-1];
    s.speakerNotes.clear();
    s.speakerNotes.text=[item.time+"   ·   "+item.title, "", ...item.body.split("\n"),
        ...(references.length ? ["", "Sources", ...references] : [])];
    if (dark || n===16) return;
    text(n,"Kicker",label.toUpperCase(),58,35,1158,26,16,{bold:true,color:rust});
    text(n,"Title",item.title,58,64,1164,66,n===11?40:46,{font:head,bold:true});
    text(n,"Slide number",String(n),1165,669,57,25,15,{color:grey,align:"right"});
}
async function image(n,file,alt,x,y,size) {
    const blob=await fs.readFile(path.join(here,"assets/december",file+".png"));
    slide(n).images.add({blob,contentType:"image/png",alt,fit:"contain",position:box(x,y,size,size),geometry:"rect"});
}
async function pictures(n,items,y,size,gap) {
    const left=(1280-items.length*size-(items.length-1)*gap)/2;
    for (const [i,[file,title,sub,color=ink]] of items.entries()) {
        const x=left+i*(size+gap);
        await image(n,file,title+". "+sub,x,y,size);
        text(n,title+" label",title,x,y+size+9,size,36,23,{align:"center",bold:true,color});
        text(n,title+" description",sub,x,y+size+46,size,49,19,{align:"center",anchor:"top",color:grey});
    }
}
function row(n,i,y,title,detail,x=355,size=25) {
    text(n,"Topic "+i,title,58,y,x-80,81,size,{font:head,bold:true,color:i===0?blue:ink});
    text(n,"Explanation "+i,detail,x,y,1222-x,81,24);
}
function foot(n,detail,top=606,height=58,size=22,color=grey) {
    text(n,"Interpretation",detail,58,top,1140,height,size,{color});
}
function table(n,values,widths,top,heights,opts={}) {
    const rows=values.length, cols=widths.length;
    const t=slide(n).tables.add({left:58,top,width:widths.reduce((a,b)=>a+b),height:heights.reduce((a,b)=>a+b),
        rows,columns:cols,columnWidths:widths,values});
    t.styleOptions={headerRow:false,bandedRows:false,firstColumn:false,lastColumn:false};
    t.borders.assign({style:"solid",fill:white,width:1});
    for(let r=0;r<rows;r++){
        t.rows[r].height=heights[r];
        for(let c=0;c<cols;c++) {
            const cell=t.getCell(r,c),focus=opts.focus===r;
            const fill=!r?ink:focus?"#FDECE6":r%2===1?tint:white;
            const color=!r?white:focus?rust:opts.blue===c?"#184EA3":ink;
            t.cells.block({row:r,column:c,rowCount:1,columnCount:1}).assign({
                fill,anchor:"middle",margins:{left:15,right:12,top:4,bottom:4},
            });
            cell.text.style={typeface:body,fontSize:r===0?21:opts.size||23,bold:!r||c===0||c===opts.bold,
                color,alignment:(opts.center||[]).includes(c)?"center":"left",verticalAlignment:"middle",wrap:"square"};
        }
    }
    return t;
}
const cref="docs/ANALYSIS_PLAN.md · Data, main test and dated deviations.";
const heldref="results/study/s45_heldout.json · COCO items 5,000–9,999, paired noise.";
const controlref="results/study/s40_caption_means.json · 1,000 development captions. Exact subtraction, equal-norm rotation and independent restoration.";
const dataref="COCO captions · Chen et al. (2015) https://arxiv.org/abs/1504.00325";
const genref="GenEval · Ghosh et al. (2023) https://arxiv.org/abs/2310.11513";
const hpsref="HPS v2 · Wu et al. (2023) https://arxiv.org/abs/2306.09341";
const sampleRef="Images come from the project's December run under runs/pod2/study/.";
const paper="LCM-LoRA · Luo et al. (2023) https://arxiv.org/abs/2311.05556";
const dino="DINOv2 · Oquab et al. (2023) https://arxiv.org/abs/2304.07193";

section(1,"",[sampleRef,"COCO 276066, development item 2. quality/none_ddim, quality_captionmeans/hyper4_b64c and quality/hyper4_full.",controlref]);
text(1,"Course","GENERATIVE MODELS FOR MULTIMEDIA · TERM PROJECT",62,111,638,31,16,{color:coral,bold:true});
text(1,"Presentation title","What do four-step\ndiffusion LoRAs learn?",62,164,609,162,49,{font:head,color:white,bold:true});
text(1,"Research question","Can fixed shifts inside a diffusion model replace an adapter that responds to each image?",62,345,582,112,27,{color:pale});
text(1,"Author","Ömer Faruk Merey",62,513,565,42,25,{color:white,bold:true});
text(1,"University","Middle East Technical University · December 2026",62,562,607,37,20,{color:pale});
const cover=[["quality_none_ddim_2","Base model",pale],["quality_captionmeans_hyper4_b64c_2","Stepwise means",coral],["quality_hyper4_full_2","Full adapter",white]];
for (const [i,[file,label,color]] of cover.entries()) {
    await image(1,file,"Giraffe, "+label,693+181*i,202,170);
    text(1,"Caption "+i,label,693+181*i,381,170,38,18,{align:"center",bold:true,color});
}
text(1,"Example setting","Hyper-SD on Stable Diffusion 1.5, four steps\nSame caption and starting noise",690,437,540,72,19,{align:"center",color:pale});

section(2,"Problem definition",[sampleRef,"COCO 531875, item 4. quality/none_ddim, pcm_full and ref_base25. All three use DDIM.","scripts/study/s7_quality.py · Four evaluations at guidance 1 and 50 at guidance 7.5.","Phased Consistency Models · Wang et al. (2024) https://arxiv.org/abs/2405.18407"]);
text(2,"Prompt","“a jar of sauce sits next to some carrots”",58,137,1164,45,26,{color:grey});
await pictures(2,[
    ["quality_none_ddim_4","Base model","4 steps, 4 evaluations",grey],
    ["quality_pcm_full_4","Base model with PCM","4 steps, 4 evaluations",blue],
    ["quality_ref_base25_4","Base model with guidance","25 steps, 50 evaluations"],
],205,328,52);
foot(2,"All three examples use the same caption, starting noise and DDIM sampler.",627,40,21);

section(3,"Related work",["LoRA · Hu et al. (2021) https://arxiv.org/abs/2106.09685",paper,
    "RL Post-Training in Diffusion Transformers Is Activation Steering · Meral et al. (2026) https://arxiv.org/abs/2611.26627",
    "One Offset, Many Models · Dang and Ngo (2026) https://arxiv.org/abs/2611.39674"]);
const papers=[
 ["Luo et al. (2023)","LCM-LoRA","A small update to the frozen model can reduce the number of denoising steps."],
 ["Meral et al. (2026)","Reward-tuned diffusion models","Fixed vectors fitted inside the model recovered much of the gain from reward training."],
 ["Dang and Ngo (2026)","Language models","Fixed offsets helped on their own. Removing them still left most of the original improvement."],
];
for(const [i,[who,where,what]] of papers.entries()){
    const y=174+132*i;
    text(3,"Authors "+i,who,58,y,412,40,26,{font:head,bold:true});
    text(3,"Study "+i,where,58,y+43,407,35,20,{color:grey});
    text(3,"Prior finding "+i,what,487,y-2,729,87,24);
}
text(3,"Gap","Do four-step image generators still work after I remove the fixed shift?",58,578,1160,76,28,{font:head,bold:true,color:rust});

section(4,"Experimental design",[paper,
    "Trajectory Consistency Distillation · Zheng et al. (2024) https://arxiv.org/abs/2402.19159",
    "Phased Consistency Models · Wang et al. (2024) https://arxiv.org/abs/2405.18407",
    "Hyper-SD · Ren et al. (2024) https://arxiv.org/abs/2404.13686",
    "Flash Diffusion · Chadebec et al. (2024) https://arxiv.org/abs/2406.02347",
    "scripts/study/adapters.py and results/study/s45_heldout.json · Sampling settings in this experiment."]);
text(4,"Backbone","Stable Diffusion 1.5 at 512 × 512 pixels, four steps without external guidance",58,143,1164,53,25);
table(4,[["Released adapter","Training approach","Sampler in this study"],
    ["LCM-LoRA","Consistency distillation","LCM"],
    ["TCD","Trajectory consistency","TCD"],
    ["PCM","Phased consistency","DDIM"],
    ["Hyper-SD","Segmented consistency and preference training","DDIM"],
    ["Flash Diffusion","Distribution matching and adversarial training","LCM"]],
    [251,633,280],222,[51,56,56,56,56,56],{size:22,center:[2]});
foot(4,"I kept each adapter’s sampler, prompt and noise fixed when comparing it with the base model and the replacements.",578,78,23);

section(5,"Data",[dataref,cref,genref,hpsref,"scripts/study/s7_quality.py · COCO val2014, one caption per image, shuffled with seed 0.","results/study/s45_nonphoto.json and results/study/s47_geneval.json."]);
text(5,"COCO heading","MS COCO 2014 validation captions",58,156,1164,49,30,{font:head,bold:true});
const cohorts=[
 ["5,000","Development captions","Three seeds per caption for the main development comparison."],
 ["5,000","Held-out captions","One paired seed per caption for the final score comparison."],
 ["64","Calibration captions","Separate COCO examples for estimating stepwise means."],
];
for(const [i,[num,title,description]] of cohorts.entries()){
    const x=58+i*397;
    text(5,"Count "+i,num,x,217,355,81,64,{bold:true,color:i===1?blue:ink});
    text(5,"Split "+i,title,x,308,375,38,24,{bold:true});
    text(5,"Use "+i,description,x,352,353,86,22,{color:grey,anchor:"top"});
}
text(5,"Static prompts","I estimated static shifts on 16 separate prompts outside COCO.",58,439,1152,51,24,{color:rust,bold:true});
text(5,"GenEval","GenEval",58,521,234,45,25,{font:head,bold:true});
text(5,"GenEval sample","553 prompts across six tasks, with eight seeds per prompt for the main comparisons.",302,515,906,62,22);
text(5,"Art prompts","HPS v2",58,600,234,45,25,{font:head,bold:true});
text(5,"Non-photo sample","800 prompts for anime, concept art and paintings.",302,596,905,51,22);

section(6,"Method",["scripts/study/s7_quality.py · Rank-one decomposition and the static shift (const2).",
    "scripts/study/s40_caption_means.py · Stepwise all-rank means (b64c). In the held-out test this form is b64.",cref]);
text(6,"Linear layer","Layer output  =  W x  +  ΔW x",58,155,1164,81,44,{bold:true,font:head});
text(6,"Equation key","W is the frozen weight matrix. The LoRA adds ΔW x for the current input x.",58,238,1164,52,24,{color:grey});
row(6,0,308,"Rank one","Keep the strongest direction in each layer. Its strength still varies with the input.",346,27);
row(6,1,402,"Static shifts","Fix that strength to its average. Use the same vector at every step.",346,27);
row(6,2,496,"Stepwise means","Average the full adapter’s output at each layer and step, using all ranks.",346,27);
foot(6,"Both fixed forms give the start token its own shift in the text keys and values of cross-attention.",607,58,21,grey);

section(7,"Experimental controls",[sampleRef,controlref,"Hyper-SD, COCO 324383, item 3, four DDIM steps. quality/hyper4_full and quality_captionmeans/hyper4_nc64o, hyper4_nrot64c, hyper4_rescue64c.",
    "The exact subtraction here uses the original full-path means. The recentered held-out intervention estimates a different mean."]);
text(7,"Question","Does the adapter depend on the direction of the shift, or just its size?",58,146,1164,52,26);
await pictures(7,[
    ["quality_hyper4_full_3","Full adapter","Original Hyper-SD output",blue],
    ["quality_captionmeans_hyper4_nc64o_3","Remove the mean","Subtract the exact stepwise shift.",rust],
    ["quality_captionmeans_hyper4_nrot64c_3","Rotated control","Subtract a 90° rotation of the same length."],
    ["quality_captionmeans_hyper4_rescue64c_3","Restore the mean","Add back a new estimate after removal.",blue],
],232,271,26);
foot(7,"One example from 1,000 development captions. I estimated the restored mean on 64 other captions.",622,42,20);

section(8,"Metrics and decision rule",[cref,"PickScore · Kirstain et al. (2023) https://arxiv.org/abs/2305.01569",
    "CMMD · Jayasumana et al. (2024) https://arxiv.org/abs/2401.09603",genref,hpsref,dino,
    "ImageReward · Xu et al. (2023) https://arxiv.org/abs/2304.05977",
    "The proposed separate PickScore reading was documented before held-out evaluation. The run proceeded before advisor review of that change."]);
text(8,"What is PickScore","PickScore predicts preference for an image given its prompt.",58,149,1164,52,26);
text(8,"Difference","Score difference  =  replacement  −  full adapter",58,211,1162,68,35,{font:head,bold:true,color:blue});
const decisions=[
    ["Paired comparison","Resample caption pairs 10,000 times to estimate a 95% confidence interval for the mean difference."],
    ["PickScore rule","The lower bound must exceed −0.10 points on at least four of five adapters."],
    ["Original joint rule","Also require an image-set distance (CMMD) no greater than 1.5 times the distance between two full-model seeds."],
];
decisions.forEach(([topic,detail],i)=>row(8,i,303+i*100,topic,detail,373,24));
foot(8,"Additional checks cover preference (HPS and ImageReward), prompt accuracy (GenEval) and image similarity (DINOv2).",601,63,21);

section(9,"Held-out results",[heldref,cref,"results/study/s52_rules.json · heldout and heldout_bias. The original joint test is indeterminate because the two seed CMMD estimates are negative."]);
text(9,"Population","5,000 held-out COCO captions, one paired seed each. Positive differences favor the replacement.",58,143,1164,58,23);
table(9,[["Adapter","Static − full","95% interval for static − full","Stepwise − full"],
    ...hosts.map((h,i)=>[names[h],format(results[i].mean),"["+format(results[i].lo)+",  "+format(results[i].hi)+"]",format(key(h,"b64").pick_minus_full.mean)])],
    [260,232,414,258],222,[54,55,55,55,55,55],{focus:5,blue:1,bold:1,center:[1,2,3],size:24});
text(9,"Joint outcome","The original joint test was inconclusive.",58,574,1164,40,25,{bold:true,color:rust});
text(9,"CMMD interpretation","Both CMMD estimates between seeds were negative, so the ratios had no usable denominator.",58,619,1164,44,22,{color:grey});

section(10,"Image fidelity",[sampleRef,heldref,"COCO 528875, held-out item 2. quality_heldout/hyper4_full, hyper4_const2 and hyper4_b64.",dino,
    "results/study/s59_readings.json · Median DINOv2 cosine distance to the full image, heldout subset."]);
text(10,"Prompt","“pans filled with assorted veggies, fruit and rice”",58,139,1164,48,26,{color:grey});
const md = form => distances.hosts.hyper4.heldout["hyper4_"+form].dino.to_full.median.toFixed(3);
await pictures(10,[
    ["quality_heldout_hyper4_full_2","Full Hyper-SD","Reference image",blue],
    ["quality_heldout_hyper4_const2_2","Static shifts","Median distance "+md("const2"),rust],
    ["quality_heldout_hyper4_b64_2","Stepwise means","Median distance "+md("b64")],
],202,340,43);
foot(10,"Distances summarize all 5,000 held-out captions. Lower DINOv2 distance means closer to the full image.",632,38,20);

section(11,"Removal and recovery",[controlref,"Each bar shows (intervention − base) / (full − base) in mean PickScore, relative to the release’s own four-step sampler. All bars use the original calibration means for subtraction.",
    "The subtraction and control arms are nc64o, nrot64c and rescue64c. The recentered nc64c arm is a separate intervention."]);
const shares = a => hosts.map(h=>controls.hosts[h].arms[h+"_"+a].gain_kept.share);
const categories = ["LCM-LoRA","TCD","PCM","Hyper-SD","Flash"];
text(11,"Study size","Share of the full adapter’s PickScore gain over its base sampler on 1,000 development captions",58,143,1164,51,23);
const axisStyle={fontSize:18,fill:ink,typeface:body};
slide(11).charts.add("bar",{
    position:box(52,208,1172,389),titlePlacement:"none",
    categories,hasLegend:true,legend:{position:"bottom",overlay:false,textStyle:{...axisStyle,fontSize:18}},
    barOptions:{direction:"column",grouping:"clustered",gapWidth:65,overlap:0},
    series:[["Remove exact mean","nc64o",orange],["Remove rotated vector","nrot64c","#8192A6"],["Restore with new mean","rescue64c",blue]]
      .map(([name,arm,fill])=>({name,values:shares(arm).map(n=>Number(n.toFixed(8))),fill,valuesFormatCode:"0%"})),
    xAxis:{position:"bottom",tickLabelPosition:"low",textStyle:axisStyle,majorGridlines:null},
    yAxis:{min:-.4,max:1.2,majorUnit:.2,numberFormatCode:"0%",textStyle:{...axisStyle,fontSize:16},majorGridlines:{fill:"#DBE1E8",width:1,style:"solid"}},
    dataLabels:{showValue:true,position:"outEnd",numberFormatCode:"0%",numberFormatSourceLinked:false,textStyle:{...axisStyle,fontSize:16,bold:true}},
    chartLine:noLine,plotAreaLine:noLine,chartFill:white,plotAreaFill:white,
});
foot(11,"Negative values fall below the base model. Restoring the mean recovered "+range(shares("rescue64c"))+" of the gain.",606,64,22);

section(12,"Exchange experiment",[sampleRef,"COCO 355817 and 371861, first development pair. quality_resample/hyper4_swap/00000.png and 00001.png.",
    "results/study/s57_resample.json · 250 caption pairs. Each forward pass exchanges the two adapter outputs while retaining the separate base streams."]);
text(12,"Description","At every layer and step, each image received the other image’s LoRA update.",58,146,1164,52,25);
await image(12,"quality_resample_hyper4_swap_0","Bus generated with adapter updates from the fried food image",58,233,335);
await image(12,"quality_resample_hyper4_swap_1","Fried food generated with adapter updates from the bus image",417,233,335);
text(12,"Bus caption","Bus prompt",58,578,335,46,23,{bold:true,align:"center"});
text(12,"Plate caption","Fried food prompt",417,578,335,46,23,{bold:true,align:"center"});
const swapped=range(hosts.map(h=>swap.hosts[h].arms.swap.gain_kept.share));
text(12,"Swap share",swapped,803,233,410,94,64,{bold:true,color:blue});
text(12,"Swap gain","of the full PickScore gain remained across the five adapters.",805,337,405,119,27,{anchor:"top"});
text(12,"Swap size","250 pairs of captions, each with its own starting noise. The base model kept its own prompt.",805,475,403,138,22,{color:grey,anchor:"top"});
foot(12,"The two outputs shown here come from the same Hyper-SD pair after the exchange.",625,39,19);

section(13,"Other benchmarks",[heldref,"results/study/s45_nonphoto.json · 800 HPS v2 non-photo prompts.",
    "results/study/s47_geneval.json · Equal weight for the six tasks. The overall margin uses a −0.03 point cutoff. Pass@8 is separate.",
    "HPS and ImageReward margins were one sixth of the range of the full scores. Holm correction across those scores within each release.",hpsref,genref]);
const extraPass=metric=>count(h=>key(h,"const2")[metric+"_minus_full"].passes_holm);
const gePassed=count(h=>gen[h+"_const2"].overall_minus_full.mean>=-.03);
text(13,"Scope","Static shifts compared with the full adapter under each benchmark’s own margin",58,146,1164,51,25);
table(13,[["Benchmark","Passed","What the comparison showed"],
    ["COCO · PickScore",pass(held)+" of 5","Flash missed the 0.10-point margin."],
    ["COCO · HPS v2.1",extraPass("hps")+" of 5","Hyper-SD and Flash missed the HPS margin."],
    ["COCO · ImageReward",extraPass("ir")+" of 5","Flash missed the ImageReward margin."],
    ["GenEval",gePassed+" of 5","Flash lost 3.8 percentage points. The limit was 3."],
    ["Art prompts · PickScore",pass(nonphoto)+" of 5","The stepwise version passed on three of five."]],
    [300,157,707],224,[52,60,60,60,60,60],{bold:1,blue:1,center:[1],size:22});
foot(13,"GenEval required all five adapters to pass. Human preference remains an open question.",592,72,23);

section(14,"Limits of the result",["results/study/s20_sd3split.json · All-rank means from 32 captions, SD3 Medium with T5, 300 evaluation captions.",
    "results/study/s20_sd35_quality.json · StepX-OPD on SD3.5 Medium, 500 captions. Static here means one vector per layer from the top singular direction.",
    "results/study/s24_matched.json · Consistent CLIP embedding shift across adapter families.",
    "results/study/s28_matched.json · Controlled training, one training seed."]);
const kept3=range(Object.values(sd3.hosts).map(h=>h.arms.b64.gain_kept.share));
const bounds=[
    [kept3,"Stable Diffusion 3 Medium","Stepwise means retained this share of the PickScore gain across three adapters on 300 captions."],
    [pc(stepX("const")),"StepX on Stable Diffusion 3.5 Medium","A static vector retained little of the gain. Rank one alone kept only "+pc(stepX("rank1"))+" on the same 500 captions."],
];
for (const [i,[value,label,reason]] of bounds.entries()) {
    const y=172+i*167;
    text(14,"Gain "+i,value,58,y,340,106,56,{bold:true,color:i===0?blue:rust});
    text(14,"Model "+i,label,414,y-1,794,49,27,{font:head,bold:true});
    text(14,"Explanation "+i,reason,414,y+57,797,80,23,{anchor:"top"});
}
text(14,"Other families","A preference LoRA also showed a strong fixed shift.",58,521,1164,51,26,{bold:true});
foot(14,"Training controls suggest that guidance and fewer steps both contribute. Their individual shares in the released adapters remain unknown.",576,83,23);

section(15,"",[heldref,controlref,"results/study/s59_readings.json · DINOv2 distance to the full adapter.",
    "docs/RESULTS.md, section 15 · Flash value-layer ablations motivate the proposed hybrid.",
    "results/study/s20_sd35_quality.json · StepX rank-one and static scores. The proposed follow-ups have not been run."]);
text(15,"Conclusion",script[14].title,62,47,1156,76,49,{font:head,color:white,bold:true});
text(15,"Main finding","Static shifts met the PickScore margin on four of five adapters. Similar scores could still hide visible changes to the image.",62,142,1100,98,29,{color:white});
text(15,"Future work heading","FUTURE WORK",62,278,1154,32,18,{color:coral,bold:true});
const nextTests=[
    ["Human preference","When people compare unlabeled pairs, which image looks better and which fits the prompt more closely?"],
    ["Flash Diffusion","How much of the lost score returns if only the attention value projections keep their full LoRA updates?"],
    ["StepX","Do stepwise averages preserve more of the gain if we keep all directions instead of just one per layer?"],
];
for(const [i,[topic,proposal]] of nextTests.entries()){
    const y=337+i*110;
    text(15,"Research topic "+i,topic,62,y,316,68,26,{font:head,color:white,bold:true});
    text(15,"Proposed experiment "+i,proposal,393,y,812,68,24,{color:pale});
}

section(16,"",[]);
text(16,"Questions",script[15].title,62,104,1156,118,84,{font:head,bold:true});
text(16,"Presenter","Ömer Faruk Merey · Middle East Technical University",62,242,1156,50,28,{color:grey});
const email="mereyomerfaruk@gmail.com";
const repo="https://github.com/OmerFarukMerey/acceleration-adapter-anatomy";
for (const [name,address,y] of [["Email",email,371],["GitHub repository",repo,506]]) {
    text(16,name+" label",name.toUpperCase(),62,y,1156,32,18,{color:rust,bold:true});
    const contact=text(16,name,address,62,y+37,1156,54,32,{color:blue,wrap:"none"});
    const uri=address===email ? "mailto:"+email : repo;
    contact.text.get(address).hyperlink={uri,isExternal:true,action:""};
}
await (await PresentationFile.exportPptx(deck)).save(output);
