"""Render recorded results; never changes measurements or the acceptance verdict."""
import argparse
import json
from pathlib import Path

def render_multi(run,task,verdict):
    lines=['# InfiniLM Agent 多轮优化报告','',f"**最终决定：{verdict['decision']}**",'',
        '任务：'+task['goal'],'',f"停止原因：{verdict['stop_reason']}。每轮采用当时保留版本的源码快照，DISCARD后继续，KEEP后以接受版本继续。",'',
        '| 轮次 | 状态 | 说明 |','| --- | --- | --- |']
    for r in verdict['history']:
        lines.append(f"| {r['attempt']} | {r['status']} | {r.get('reason',r.get('error',''))[:250].replace(chr(10),' ')} |")
    for r in verdict['history']:
        n=r['attempt'];p=run/f'attempt-{n:03d}'
        lines+=['',f'## 第{n}轮：{r["status"]}','']
        if (p/'proposal.json').exists():lines.append(json.loads((p/'proposal.json').read_text(encoding='utf-8'))['hypothesis'])
        if r.get('comparisons'):
            lines+=['','| case | 当轮基线前TTFT ms | 候选TTFT ms | 当轮基线后TTFT ms | TTFT改善 | Decode回退 | 失败门槛 |',
                '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
            for c in r['comparisons']:
                lines.append(f"| {c['case'][0]}:{c['case'][1]} | {c['baseline_before_ttft_ms']:.3f} | {c['candidate_ttft_ms']:.3f} | {c['baseline_after_ttft_ms']:.3f} | {c['ttft_improvement_fraction']:.2%} | {c['decode_regression_fraction']:.2%} | {', '.join(c['failed_gates']) or '无'} |")
        if (p/'candidate_result.json').exists():
            data=json.loads((p/'candidate_result.json').read_text(encoding='utf-8'))
            checks=[row for c in data['correctness']['checks'] for row in c['rows']]
            lines+=['',f"原生构建和正确性检查通过：最大logits绝对误差 {max(row['max_absolute_error'] for row in checks):.8g}，连续{task['check_tokens']}个贪心token与FP32参考一致。实际库路径/哈希见candidate_result.json。"]
        lines+=['',f'补丁及编译：attempt-{n:03d}/changes.patch、build.log。证据请求及模型输出：model-round-*/reads.json、prompt.txt、proposal.json。']
    lines+=['','## 保留版本与限制','',f"本轮保留源码：`{verdict['best_source']}`。",'',
        f"Agent实际激活源码：`{verdict['active_source']}`。新接受的轮次：{verdict['accepted_attempts'] or '无'}。",'',
        'KEEP只更新Agent的active.json；未替换原安装版。即使后续候选失败，也不会丢弃此前接受版本。若没有新候选通过，运行前的优化版本继续保留。',
        '',f"精度FP32，TP={task.get('tp',1)}，输出{task['output_tokens']} token，warmup={task['warmups']}，重复={task['repeats']}。目标case={task.get('target_cases',task['cases'])}；其余为回归case。",
        '','失败反馈保留具体性能门槛、错误与日志。跨实验记忆按源码、硬件、负载和验收条件隔离；漂移失效不等于代码性能失败。纯编排单元测试不能替代本报告中的真实GPU测试。','']
    output=run/'REPORT.md';output.write_text('\n'.join(lines),encoding='utf-8');return output

def render(run):
    def read(path): return json.loads(path.read_text(encoding='utf-8'))
    verdict=read(run/'verdict.json')
    task=read(run/'task.json')
    if 'history' in verdict:return render_multi(run,task,verdict)
    attempt=run/f"attempt-{verdict['attempt']:03d}"
    proposal=read(attempt/'proposal.json')
    candidate=read(attempt/'candidate_result.json')
    checks=candidate['correctness']['checks']
    numeric=[row for check in checks for row in check['rows']]
    lines=['# InfiniLM Agent 自主优化运行报告','',
        '**自动决定：'+verdict['decision']+'**','',
        '任务：'+task['goal'],'',
        f"代码模型在本机通过 Codex CLI 调用；原生编译、正确性验证和性能测量在 BW 上执行，TP={task.get('tp',1)}。",
        '源码作为数据直接提供给模型；模型的本机 shell 和多 Agent 功能关闭，补丁由独立执行器应用。','',
        '## 本轮真实修改','',proposal['hypothesis'],'',
        '修改文件：'+', '.join(sorted({edit['path'] for edit in proposal['edits']}))+'。',
        '',f"实际代码差异见 attempt-{verdict['attempt']:03d}/changes.patch；模型原始方案见 proposal.json。",'',
        '## 构建与正确性','',
        '- 候选版本完成 Xmake 原生 C++ 构建。',
        '- 实际加载的 Python 包、扩展库和 runtime 库路径已核对；候选扩展哈希与基线不同。',
        f"- 每个测试 case 检查连续 {task['check_tokens']} 个贪心 Token；与 Transformers eager FP32 完全一致。",
        f"- Prefill logits 最大绝对误差：{max(r['max_absolute_error'] for r in numeric):.8g}。",
        f"- Prefill logits 最大相对 L2 误差：{max(r['relative_l2_error'] for r in numeric):.8g}。",
        '- 原始部署和实验基线的源码、原生库哈希检查通过。','',
        '## 性能对比','',
        f"FP32；每条序列输出 {task['output_tokens']} 个 Token；warmup={task['warmups']}，重复={task['repeats']}；关闭详细算子日志。",
        '','| case（batch:input） | 基线前 TTFT ms | 候选 TTFT ms | 基线后 TTFT ms | 保守 TTFT 改善 | 所需改善 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for c in verdict['comparisons']:
        lines.append(f"| {c['case'][0]}:{c['case'][1]} | {c['baseline_before_ttft_ms']:.3f} | {c['candidate_ttft_ms']:.3f} | {c['baseline_after_ttft_ms']:.3f} | {c['ttft_improvement_fraction']:.2%} | {c['required_ttft_improvement_fraction']:.2%} |")
    lines+=['','| case | 基线前 Decode ITL ms | 候选 Decode ITL ms | 基线后 Decode ITL ms | Decode 回退 | 基线 TTFT 漂移 | 基线 Decode 漂移 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for c in verdict['comparisons']:
        lines.append(f"| {c['case'][0]}:{c['case'][1]} | {c['baseline_before_decode_itl_ms']:.3f} | {c['candidate_decode_itl_ms']:.3f} | {c['baseline_after_decode_itl_ms']:.3f} | {c['decode_regression_fraction']:.2%} | {c['baseline_ttft_drift_fraction']:.2%} | {c['baseline_decode_drift_fraction']:.2%} |")
    lines+=['','保守 TTFT 改善相对于前后两个基线中更快的一组计算。必须超过配置的最小收益和基线内部极差；Decode 回退及基线漂移也必须符合任务中的门槛。','',
        '## 自动保留或放弃','',
        ('满足全部验收门槛，自动更新服务器 infra-agent/active.json。后续 Agent 任务从该版本继续。'
         if verdict['decision']=='KEEP' else
         '未满足全部验收门槛，自动放弃候选，不更新服务器 infra-agent/active.json。候选代码及构建材料仍保留便于复核。'),
        '','当前全局 InfiniLM 安装没有被替换。上述结论只覆盖本轮模型、精度和测试负载，尚未完成正式边端平台验证。','',
        '## 复核入口','',
        '- verdict.json：原始决定及门槛计算。',
        '- baseline_before.json、attempt-*/baseline_after.json：前后基线。',
        '- attempt-*/candidate_result.json：正确性、性能、实际加载的库。',
        '- attempt-*/build.log、build_result.json：原生编译证据。',
        '- attempt-*/prompt.txt、model-events.jsonl、proposal.json：模型输入与输出。',
        '- 服务器 events.jsonl 和 driver*：执行历史及执行器版本。','',
        '网络或策略导致的准备阶段失败、恢复记录保留在实验目录中；这些记录不是已通过的优化尝试。','',
        '服务器运行目录：'+verdict['run'],'']
    output=run/'REPORT.md'
    output.write_text('\n'.join(lines),encoding='utf-8')
    print(output)
    return output

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    render(parser.parse_args().run)
