"""Verify narrative links select explicit views without changing evidence."""

import copy
import json
from typing import Any

import pytest
from site_builder.content import contextual_links, render_markdown
from site_builder.evidence import DatasetEvidence
from test_resource_links import node


def panel(task: str, index: int) -> DatasetEvidence:
    """Build an invented panel whose index is unrelated to its task."""
    return DatasetEvidence(index, task + "-invented", task, 10, 2, "a" * 64, [], "", "", "", "")


@pytest.mark.parametrize(
    "alias,target",
    [("figure-1", "roc-title"), ("figure-2", "resource-title"), ("table-1", "table-title")],
)
def test_explicit_view_links_resolve_task_not_active_panel(alias: str, target: str) -> None:
    source = render_markdown(f"[Keep *this*](#{alias}?dataset=animals&models=all)")
    for index in (0, 7):
        result = contextual_links(source, [panel("sharks", 2), panel("animals", index)])
        assert f'href="#{target}-{index}?dataset=animals&amp;models=all"' in result
        assert "Keep <em>this</em>" in result
        assert "data-active-dataset" not in result
    missing = contextual_links(source, [panel("sharks", 2)])
    assert f'href="#{alias}?dataset=animals&amp;models=all"' in missing
    ambiguous = contextual_links(source, [panel("animals", 0), panel("animals", 1)])
    assert ambiguous == missing


MODELS = ["gpt_6_luna_chat", "gpt_6_luna_decisions", "microsoft_decision_1", "d3_27b_q4_k_m"]


def rows(inputs: tuple[str, ...] = ("title", "title_and_desc")) -> list[dict[str, Any]]:
    """Supply complete invented configurations with a plottable binary point."""
    return [
        {"kind": "measured", "model": model, "prompt": prompt, "input": input_, "point": [0.1, 0.8]}
        for model in MODELS
        for prompt in ("zero-shot", "few-shot")
        for input_ in inputs
    ]


@pytest.mark.parametrize(
    "task,input_", [("sharks", "title_and_desc"), ("animals", "title"), ("birds", "combined_text")]
)
def test_default_roc_view_selects_plottable_zero_shot_models(task: str, input_: str) -> None:
    alternate = "title_and_desc" if input_ == "title" else "title"
    evidence = rows((input_, alternate))
    evidence.append({"kind": "published", "series": "published-point", "point": [0.3, 0.9]})
    evidence.append({"kind": "published", "series": "f1-only"})
    result = node(
        r"""
      const api=require(process.argv[1]);
      const [task,input,rows]=PARAMETERS;
      const full=api.defaultSelection(task+'-invented', rows);
      const matches=row=>row.kind==='measured' && row.input===input && row.prompt==='zero-shot';
      const missing=rows.find(matches);
      delete missing.point;
      const partial=api.defaultSelection(task+'-invented', rows);
      const selected=api.selectRows(api.plottableRows(rows), partial);
      process.stdout.write(JSON.stringify({full,partial,selected}));
    """.replace("PARAMETERS", json.dumps([task, input_, evidence])),
        "site/report.js",
    )
    assert result["full"] == {
        "model": MODELS,
        "prompt": ["zero-shot"],
        "input": [input_],
        "baselines": ["published-point"],
    }
    assert result["partial"]["model"] == MODELS[1:]
    assert len(result["selected"]) == len(MODELS)


def test_roc_curve_and_point_styles_include_input_and_prompt() -> None:
    result = node(
        r"""
      const {rocStyle}=require(process.argv[1]);
      const inputs=['title','title_and_desc','combined_text'];
      const styles=inputs.map(input=>['zero-shot','few-shot'].map(prompt=>
        rocStyle({kind:'measured',input,prompt,points:[[0,0],[1,1]]})));
      const symbols=inputs.map(input=>rocStyle({kind:'measured',input,point:[0.1,0.8]}).symbol);
      const chatSymbols=inputs.map(input=>rocStyle(
        {kind:'measured',model:'gpt_6_luna_chat',input,point:[0.1,0.8]}).symbol);
      const published=['text','text-image'].map(input_modality=>
        rocStyle({kind:'published',input_modality}).symbol);
      process.stdout.write(JSON.stringify({styles,symbols,chatSymbols,published}));
    """,
        "site/report.js",
    )
    assert [[style["dash"] for style in pair] for pair in result["styles"]] == [
        ["15px,5px", "3px,3px"],
        ["solid", "9px,3px,3px,3px"],
        ["solid", "9px,3px,3px,3px"],
    ]
    assert result["styles"][1][0]["zorder"] > result["styles"][0][0]["zorder"]
    assert result["symbols"] == ["diamond", "diamond-open", "diamond-open"]
    assert result["chatSymbols"] == ["diamond-open", "diamond", "diamond"]
    assert result["published"] == ["x", "square"]


def test_roc_smoothing_preserves_endpoints_and_monotonicity() -> None:
    # Include a nonzero starting point plus horizontal, vertical and tied-score jumps.
    points = [(0.125, 0.25), (0.25, 0.25), (0.25, 0.5), (0.5, 0.75), (1, 1)]
    result = node(
        """
        const {rocLine}=require(process.argv[1]), points=POINTS;
        process.stdout.write(JSON.stringify([0,1,50,100].map(value=>rocLine(points,value))));
        """.replace("POINTS", json.dumps(points)),
        "site/report.js",
    )
    measured = [(x * 100, y * 100) for x, y in points]
    assert result[0] == {
        "x": [x for x, _ in measured],
        "y": [y for _, y in measured],
        "shape": "hv",
    }
    for line in result[1:]:
        assert line["shape"] == "linear"
        curve = list(zip(line["x"], line["y"], strict=True))
        assert len(curve) == 1025
        assert curve[0] == measured[0]
        assert curve[-1] == measured[-1]
        assert all(
            x0 <= x1 and y0 <= y1 for (x0, y0), (x1, y1) in zip(curve[:-1], curve[1:], strict=True)
        )
    assert result[1] != result[2]


def test_roc_smoothing_averages_a_right_angle_by_path_distance() -> None:
    result = node(
        """
        const {rocLine}=require(process.argv[1]);
        const coarse=[[0,0],[0.5,0],[0.5,0.5]];
        const dense=[[0,0],[0.125,0],[0.125,0],[0.375,0],[0.5,0],[0.5,0.25],[0.5,0.5]];
        const line=rocLine(coarse,100);
        const denseLine=rocLine(dense,100);
        const difference=Math.max(...['x','y'].flatMap(axis=>
          line[axis].map((value,i)=>Math.abs(value-denseLine[axis][i]))));
        process.stdout.write(JSON.stringify({
          center:[line.x[512],line.y[512]],
          difference,
          empty:rocLine([],100),
          stationary:rocLine([[0.25,0.5],[0.25,0.5]],100)
        }));
        """,
        "site/report.js",
    )
    # The five-point-wide legs on either side of the corner contribute equal area.
    assert result["center"] == pytest.approx([48.75, 1.25])
    assert result["difference"] < 1e-10
    assert result["empty"] == {"x": [], "y": [], "shape": "hv"}
    assert result["stationary"] == {"x": [25, 25], "y": [50, 50], "shape": "hv"}


def test_roc_legend_groups_visible_configurations_in_checkbox_order() -> None:
    result = node(
        """
        const {rocLegendGroups}=require(process.argv[1]);
        const row=(model,prompt,input)=>({kind:'measured',model,prompt,input});
        const evidence=[
          row('d3_27b_q4_k_m','few-shot','title_and_desc'),
          row('gpt_6_luna_chat','zero-shot','title'),
          {kind:'published',model:'LTS-text'},
          row('d3_27b_q4_k_m','zero-shot','combined_text'),
          row('d3_27b_q4_k_m','few-shot','title'),
          row('d3_27b_q4_k_m','zero-shot','title'),
        ];
        const references=[{name:'Random review'},{name:'95% TPR reference'}];
        const snapshot=rows=>rocLegendGroups(rows,references).map(
          group=>[group.name,group.entries.map(entry=>entry.name)]);
        process.stdout.write(JSON.stringify({
          full:snapshot(evidence),
          hidden:snapshot(evidence.filter(row=>row.model!=='gpt_6_luna_chat'))
        }));
        """,
        "site/report.js",
    )
    assert result["full"] == [
        ["GPT-6 Luna Chat", ["Zero-shot · Title"]],
        [
            "d3",
            [
                "Zero-shot · Title",
                "Zero-shot · title + desc",
                "Few-shot · Title",
                "Few-shot · title + desc",
            ],
        ],
        ["Published baselines", ["LTS · Text"]],
        ["Reference lines", ["Random review", "95% TPR reference"]],
    ]
    assert result["hidden"] == result["full"][1:]


@pytest.mark.parametrize(
    "options,inputs,models,prompts,selected_inputs",
    [
        (
            {"models": "all", "prompts": "zero-shot", "inputs": "title"},
            ("title",),
            MODELS,
            ["zero-shot"],
            ["title"],
        ),
        (
            {"models": "all", "prompts": "zero-shot", "inputs": "title_and_desc"},
            ("combined_text",),
            MODELS,
            ["zero-shot"],
            ["combined_text"],
        ),
        (
            {"models": "decision", "prompts": "zero-shot", "inputs": "title,title_and_desc"},
            ("title", "title_and_desc"),
            MODELS[1:],
            ["zero-shot"],
            ["title", "title_and_desc"],
        ),
        (
            {
                "models": "gpt_6_luna_chat,gpt_6_luna_decisions",
                "prompts": "zero-shot,few-shot",
                "inputs": "title",
            },
            ("title",),
            MODELS[:2],
            ["zero-shot", "few-shot"],
            ["title"],
        ),
    ],
)
def test_requested_narrative_roc_views_preserve_baselines_and_source(
    options: dict[str, str],
    inputs: tuple[str, ...],
    models: list[str],
    prompts: list[str],
    selected_inputs: list[str],
) -> None:
    available = rows(inputs)
    selection = {
        "model": [MODELS[-1]],
        "prompt": ["few-shot"],
        "input": [inputs[0]],
        "baselines": ["chosen-reference"],
    }
    original = copy.deepcopy([available, selection])
    result = node(
        "const api=require(process.argv[1]);const rows="
        + json.dumps(available)
        + ",selection="
        + json.dumps(selection)
        + ";process.stdout.write(JSON.stringify({view:api.linkedRocSelection(rows,selection,"
        + json.dumps(options)
        + "),rows,selection}));",
        "site/report.js",
    )
    assert result["view"]["selection"] == {
        "model": models,
        "prompt": prompts,
        "input": selected_inputs,
        "baselines": ["chosen-reference"],
    }
    assert [result["rows"], result["selection"]] == original


@pytest.mark.parametrize("missing", ["model", "prompt", "input", "combination"])
def test_unavailable_roc_request_is_explicit_and_atomic(missing: str) -> None:
    available = rows()
    options = {"models": "all", "prompts": "zero-shot", "inputs": "title,title_and_desc"}
    if missing == "combination":
        available.pop(0)
    else:
        field = {"model": "models", "prompt": "prompts", "input": "inputs"}[missing]
        options[field] = "unavailable"
    selection = {"model": [MODELS[-1]], "prompt": ["few-shot"], "input": ["title"], "baselines": []}
    result = node(
        "const api=require(process.argv[1]),selection="
        + json.dumps(selection)
        + ";process.stdout.write(JSON.stringify({view:api.linkedRocSelection("
        + json.dumps(available)
        + ",selection,"
        + json.dumps(options)
        + "),selection}));",
        "site/report.js",
    )
    assert "unavailable" in result["view"]["error"].lower()
    assert result["selection"] == selection


def test_linked_table_grouping_replaces_both_dimensions_and_rejects_unavailable() -> None:
    result = node(
        r"""
      const api=require(process.argv[1]);
      const controls=['input','prompt'].map(value=>({value,checked:true,addEventListener(){}}));
      const table={innerHTML:'',querySelector:()=>({outerHTML:'caption'})}, status={};
      const figure={dataset:{},querySelectorAll:()=>controls,
        querySelector:s=>s==='.table-grouping-data'?{textContent:JSON.stringify({none:'original',input:'inputs',prompt:'prompts','input,prompt':'both'})}:s==='table'?table:status};
      api.initializeTableGrouping({querySelectorAll:()=>[figure]});
      figure.applyTableView('input');
      const first={html:table.innerHTML,checked:controls.map(c=>c.checked)};
      figure.applyTableView('prompt');
      const second={html:table.innerHTML,checked:controls.map(c=>c.checked)};
      const error=figure.applyTableView('unavailable');
      process.stdout.write(JSON.stringify({first,second,error,final:controls.map(c=>c.checked)}));
    """,
        "site/report.js",
    )
    assert result["first"] == {"html": "captioninputs", "checked": [True, False]}
    assert result["second"] == {"html": "captionprompts", "checked": [False, True]}
    assert "unavailable" in result["error"]
    assert result["final"] == [False, True]


@pytest.mark.parametrize("fragment", ["figure-1", "roc-title-99", "figure-2", "resource-title-99"])
def test_view_navigation_direct_repeat_history_and_explicit_errors(fragment: str) -> None:
    result = node(
        r"""
      const fs=require('fs'),vm=require('vm'),events={},clicks={},calls=[];
      let status=null,scrolls=0,activated=0;
      const location={hash:'#FRAGMENT?dataset=animals&VIEW_SETTINGS',
        origin:'https://example.invalid',pathname:'/report.html',search:''};
      const originalHash=location.hash;
      const panel={id:'panel-7',dataset:{datasetKey:'animals-invented'},
        hidden:true,parentElement:null,
        tagName:'SECTION',getAttribute:name=>name==='role'?'tabpanel':'tab-7',
        applyResourceView:async group=>{calls.push(group);return null},
        applyRocView:async options=>{calls.push(options);return null}};
      const figure={applyTableView:group=>{calls.push(group);return null}};
      const target={id:'roc-title-7',parentElement:panel,tagName:'H3',
        scrollIntoView:()=>scrolls++,closest:()=>figure};
      panel.querySelector=()=>target;
      const main={querySelector:()=>null,querySelectorAll:s=>s==='.dataset-panel'?[panel]:[],
        prepend:el=>{status=el}};
      const document={baseURI:'https://example.invalid/report.html',
        querySelector:s=>s==='main'?main:s==='.page-index nav'?{replaceChildren(){}}:
          s==='.page-index details'?{addEventListener(){}}:
          {getBoundingClientRect:()=>({bottom:80})},
        querySelectorAll:()=>[],getElementById:id=>id==='tab-7'?{click:()=>{panel.hidden=false;activated++}}:
          id==='report-view-message'?status:null,
        createElement:()=>({setAttribute(){},scrollIntoView(){},remove(){status=null}}),
        addEventListener:(name,fn)=>clicks[name]=fn};
      const context=vm.createContext({document,location,URL,URLSearchParams,
        window:{addEventListener:(name,fn)=>events[name]=fn},
        matchMedia:()=>({matches:false,addEventListener(){}}),
        MutationObserver:class {observe(){}},requestAnimationFrame:fn=>fn()});
      vm.runInContext(fs.readFileSync(process.argv[1],'utf8'),context);
      const tick=()=>new Promise(setImmediate);
      (async()=>{
        await tick();
        let prevented=false;
        const link={href:document.baseURI+location.hash,target:'',hasAttribute:()=>false};
        clicks.click({button:0,target:{closest:()=>link},preventDefault(){prevented=true}});
        await tick();
        for(const group of ['input','prompt']) {
          location.hash='#table-1?dataset=animals&group='+group;events.hashchange();await tick();
        }
        location.hash=originalHash;events.hashchange();await tick();
        const count=calls.length;
        location.hash='#figure-1?dataset=missing&models=all';events.hashchange();await tick();
        const missing=status.textContent;
        location.hash='#figure-1?dataset=animals&bogus=bad';events.hashchange();await tick();
        const unsupported=status.textContent;
        location.hash='#figure-1?dataset=animals&models=all&models=decision';
        events.hashchange();await tick();
        process.stdout.write(JSON.stringify({calls,count,prevented,scrolls,activated,missing,
          unsupported,repeated:status.textContent}));
      })();
    """.replace("FRAGMENT", fragment).replace(
            "VIEW_SETTINGS",
            "group=prompt"
            if fragment in {"figure-2", "resource-title-99"}
            else "models=all&prompts=zero-shot&inputs=title",
        ),
        "site/site.js",
    )
    view: str | dict[str, str] = (
        "prompt"
        if fragment in {"figure-2", "resource-title-99"}
        else {"models": "all", "prompts": "zero-shot", "inputs": "title"}
    )
    assert result["calls"] == [view, view, "input", "prompt", view]
    assert result["count"] == 5 and result["prevented"]
    assert result["activated"] == 1 and result["scrolls"] == 5
    assert "missing" in result["missing"]
    assert "unsupported" in result["unsupported"]
    assert "repeated" in result["repeated"]


@pytest.mark.parametrize("fields", [["input", "prompt"], ["prompt"], []])
def test_resource_presets_apply_available_grouping_atomically(fields: list[str]) -> None:
    result = node(
        r"""
      const api=require(process.argv[1]);
      const controls=FIELDS.map(value=>({value,checked:false,addEventListener(){}}));
      const views=Object.fromEntries(['none','input','prompt','input,prompt'].map(key=>
        [key,{fields:key==='none'?[]:key.split(','),rows:[{series:'invented',model:'m',
          input:'title',prompt:'zero-shot',cost_per_advert:0.1,latency_per_advert:1,
          cost_sd:0,latency_sd:0,inputs:['title'],prompts:['zero-shot'],count:1}]}]));
      const elements={},renders=[];
      const panel={querySelectorAll:()=>controls,querySelector:s=>elements[s]??={style:{}},
        applyRocView:'unchanged',tableState:'unchanged'};
      const Plotly={react:async(el,traces)=>renders.push(traces)};
      api.initializeResources(panel,views,Plotly,()=>{},'invented');
      (async()=>{
        const group=FIELDS.join(',')||'none';
        const success=await panel.applyResourceView(group);
        const selected=controls.map(c=>c.checked);
        const error=await panel.applyResourceView('unavailable');
        const afterError=controls.map(c=>c.checked);
        await panel.applyResourceView('none');
        process.stdout.write(JSON.stringify({success,selected,error,afterError,
          cleared:controls.map(c=>c.checked),renders:renders.length,
          roc:panel.applyRocView,table:panel.tableState}));
      })();
    """.replace("FIELDS", json.dumps(fields)),
        "site/report.js",
    )
    assert result["success"] is None
    assert result["selected"] == [True] * len(fields)
    assert "unavailable" in result["error"]
    assert result["afterError"] == result["selected"]
    assert result["cleared"] == [False] * len(fields)
    assert result["renders"] == 3
    assert result["roc"] == result["table"] == "unchanged"
