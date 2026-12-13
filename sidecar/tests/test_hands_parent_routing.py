"""Parent affinity survives a restart without widening mobile or group access."""
import asyncio
from datetime import timedelta
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from fastapi import HTTPException
from pydantic import ValidationError
import pytest

from colonymind.hands import definitions, wire
from test_hands_controller import c  # noqa: F401

pytestmark = pytest.mark.asyncio


def key():
    return str(uuid4())


async def enqueue(c, parent=None):
    definition = await c.save_definition(definitions.CreateDefinition(name='Reviewer'), 'create')
    brief = definitions.TaskBrief(brief='Inspect')
    result = await c.queue_definition_task(definition['id'], brief, key(), trusted_parent=parent)
    return result['id']


async def claim(c, parent=None, **kwargs):
    args = definitions.QueueClaim(parent_session=parent, **kwargs)
    return (await c.claim_definition_tasks(args, key()))['tasks']


def runtime(c):
    loop = asyncio.get_running_loop()
    calls = []
    dispatched = []
    def post(path, body, request_key):
        calls.append((path, body))
        if path.endswith('/claim'):
            coro = c.claim_definition_tasks(definitions.QueueClaim(**body), request_key)
        else:
            assert path.endswith('/release')
            coro = c.release_definition_claim(definitions.QueueRelease(**body), request_key)
        return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=10)

    def dispatch(tasks, *, session_id, plan_key, context_override):
        dispatched.append((tasks[0], session_id, context_override))
        return {'hands': [{'status': 'running'}]}

    def context(sid):
        return {'origin': 'owner_turn', 'chat_type': 'dm', 'platform': 'example',
                'origin_ref': {'chat': sid, 'platform': 'example', 'message_id': 'msg'}}

    sessions = ['prior', 'latest']
    return SimpleNamespace(contexts={s: context(s) for s in sessions},
        parents={s: SimpleNamespace(session_id=s) for s in sessions},
        _parent_seen={'latest': 2, 'prior': 1}, sessions=None,
        authorized_owner=lambda sid: True, parent_standing=lambda sid: 'owner',
        client=SimpleNamespace(post=post), config={'max_running': 1},
        calls=calls, dispatch_tasks=dispatch, dispatched=dispatched)


def plugin():
    path = Path(__file__).resolve().parents[2] / 'plugins/colonymind-hands/definitions.py'
    spec = importlib.util.spec_from_file_location('pickup', path)
    pickup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pickup)
    return pickup


async def test_host_only_parent_and_idempotency(c):
    for field in ['trusted_parent', 'bound_parent', 'parent_session', 'other_parents']:
        with pytest.raises(ValidationError):
            definitions.TaskBrief(brief='Inspect', **{field: 'chosen'})
    definition = await c.save_definition(definitions.CreateDefinition(name='Reviewer'), 'create')
    args = (definition['id'], definitions.TaskBrief(brief='Inspect'), key())
    first = await c.queue_definition_task(*args, trusted_parent='prior')
    assert await c.queue_definition_task(*args, trusted_parent='prior') == first
    for other in ('latest', None):
        with pytest.raises(HTTPException) as err:
            await c.queue_definition_task(*args, trusted_parent=other)
        assert err.value.status_code == 409
    with pytest.raises(ValueError):
        await c.queue_definition_task(*args, trusted_parent=' ')


async def test_affinity_survives_lease_loss_and_restart(c):
    tid = await enqueue(c, 'prior')
    assert not await claim(c)
    assert not await claim(c, 'latest', task_id=tid)
    first, = await claim(c, 'prior')
    await c.close()
    await c.connect()
    c.test_time[0] += timedelta(seconds=31)
    assert not await claim(c, 'latest')
    fresh, = await claim(c, 'prior')
    assert fresh['task_id'] == tid and first['claim_token'] != fresh['claim_token']
    with pytest.raises(HTTPException, match='definition_claim_invalid'):
        await c.definition_claim(tid, fresh['claim_token'], 'latest')


async def test_unavailable_bindings_do_not_starve_ready_tasks(c):
    for _ in range(101):
        await enqueue(c, 'missing')
    legacy = await enqueue(c)
    pinned = await enqueue(c, 'prior')
    rt = runtime(c)
    rt.config['max_running'] = 2
    await asyncio.to_thread(plugin().pump, rt)
    assert {(task['continue'], sid) for task, sid, _ in rt.dispatched} == {
        (legacy, 'latest'), (pinned, 'prior')}


@pytest.mark.parametrize('loss', ['missing', 'alias', 'group', 'child', 'guest', 'revoked'])
async def test_bound_ineligible_parent_never_falls_back(c, loss):
    tid = await enqueue(c, 'prior')
    rt = runtime(c)
    if loss == 'missing':
        rt.parents.pop('prior')
    if loss == 'alias':
        rt.parents['prior'].session_id = 'rotated'
    if loss == 'group':
        rt.contexts['prior']['chat_type'] = 'group'
    if loss == 'child':
        rt.parents['prior']._delegate_depth = 1
    if loss == 'guest':
        rt.parent_standing = lambda sid: 'guest' if sid == 'prior' else 'owner'
    if loss == 'revoked':
        rt.authorized_owner = lambda sid: sid != 'prior'
    await asyncio.to_thread(plugin().pump, rt)
    assert rt.calls and not rt.dispatched
    row = await c.one('SELECT claim_token FROM definition_task_dispatch WHERE task_id=?', (tid,))
    assert row['claim_token'] is None


async def test_parent_lost_between_claim_and_dispatch(c):
    tid = await enqueue(c, 'prior')
    rt = runtime(c)
    actual = rt.client.post
    def race(path, body, request_key):
        response = actual(path, body, request_key)
        rt.parents.pop('prior', None)
        return response
    rt.client.post = race
    await asyncio.to_thread(plugin().pump, rt)
    assert not rt.dispatched and rt.calls[-1][0].endswith('/release')
    assert not await claim(c, 'latest')
    assert (await claim(c, 'prior'))[0]['task_id'] == tid


async def test_binding_and_durable_return_to_earlier_owner(c):
    tid = await enqueue(c, 'prior')
    rt = runtime(c)
    await asyncio.to_thread(plugin().pump, rt)
    (task, session, context), = rt.dispatched
    assert session == 'prior' and context['origin_ref']['chat'] == 'prior'
    body = wire.PlanRequest(parent_session=session, turn='turn-1', origin='own',
                            origin_ref=context['origin_ref'], tasks=[task])
    plan, = (await c.plan(body, key()))['plans']
    bind = definitions.QueueBind(task_id=tid, hand_id=plan['hand_id'], claim_token=task['queue_claim'])
    assert (await c.bind_definition_claim(bind, key()))['bound']
    await c.close()
    await c.connect()
    row = await c.one('SELECT owner_ref FROM obligations WHERE id='
                      '(SELECT obligation_id FROM tasks WHERE id=?)', (tid,))
    ref = row['owner_ref']
    assert (json.loads(ref) if isinstance(ref, str) else ref)['chat'] == 'prior'
    assert not await claim(c, 'prior')


from test_hands_companion_contract import phone  # noqa: F401,E402


async def test_scoped_relay_and_immutable_channel_binding(c, phone):
    profile = await c.save_definition(definitions.CreateDefinition(name='Reviewer'), 'create')
    path = '/v1/hands/definitions/' + profile['id'] + '/tasks'
    body = {'brief': 'Check timetable', 'owner_binding': {
        'session': 'prior', 'chat': 'original', 'platform': 'companion', 'source_hash': 'f'*64}}
    headers = {'Idempotency-Key': key()}
    for auth in ['instance', 'narrow']:
        response = await phone.post(path, json=body, headers={**headers, 'Authorization': 'Bearer '+auth})
        assert response.status_code == 403
    first = await phone.post(path, json=body, headers=headers)
    assert first.status_code == 200, first.text
    assert 'owner_binding' not in first.text and 'prior' not in first.json().keys()
    assert (await phone.post(path, json=body, headers=headers)).json() == first.json()
    for field in ['session','chat','source_hash','platform']:
        changed = {**body, 'owner_binding': {**body['owner_binding'], field: 'a'*64}}
        result = await phone.post(path, json=changed, headers=headers)
        assert result.status_code == (403 if field == 'platform' else 409)
    rt = runtime(c)
    await asyncio.to_thread(plugin().pump, rt)
    assert rt.dispatched == []
    row, = await claim(c, 'prior')
    task = {'goal': row['brief'], 'continue': row['task_id'], 'queue_claim': row['claim_token']}
    for chat, platform in [('wrong','companion'),('original','other')]:
        req = wire.PlanRequest(parent_session='prior', turn='t1', origin='own',
              origin_ref={'chat':chat,'message_id':'m','platform':platform}, tasks=[task])
        with pytest.raises(HTTPException, match='definition_claim_invalid'):
            await c.plan(req, key())
    req = wire.PlanRequest(parent_session='prior',turn='t2',origin='own',
        origin_ref={'platform':'companion','chat':'original','message_id':'m'},tasks=[task])
    plan, = (await c.plan(req,key()))['plans']
    assert (await c.one('SELECT state FROM hands WHERE id=?', (plan['hand_id'],)))['state'] == 'reserved'


async def test_upgrade_v5_keeps_existing_queue(c):
    import sqlite3
    tid = await enqueue(c)
    path = c.store.path
    await c.close()
    with sqlite3.connect(path) as db:
        for col in ['bound_parent', 'bound_route']:
            db.execute('ALTER TABLE definition_task_queue DROP COLUMN ' + col)
        db.execute('PRAGMA user_version=5')
    await c.connect()
    row = await c.one('SELECT bound_parent, bound_route FROM definition_task_queue WHERE task_id=?',(tid,))
    assert row == {'bound_parent':None, 'bound_route':None}
    assert (await claim(c, 'older'))[0]['task_id'] == tid


async def test_idle_pump_does_not_resolve_every_parent(c):
    rt = runtime(c)
    for i in range(200):
        sid = f'parent-{i}'
        rt.parents[sid] = SimpleNamespace(session_id=sid)
        rt.contexts[sid] = {**rt.contexts['prior']}
    probes = []
    rt.authorized_owner = lambda sid: probes.append(sid) or True
    await asyncio.to_thread(plugin().pump, rt)
    assert probes == ['latest']


async def test_upgrade_rolls_back_partial_ddl_and_recovers(c, monkeypatch):
    import sqlite3
    from colonymind.hands import definitions_schema

    tid = await enqueue(c)
    path = c.store.path
    await c.close()
    with sqlite3.connect(path) as db:
        for col in ['bound_parent', 'bound_route']:
            db.execute('ALTER TABLE definition_task_queue DROP COLUMN ' + col)
        db.execute('PRAGMA user_version=5')
    with monkeypatch.context() as fail:
        fail.setattr(definitions_schema, 'PARENT_QUEUE_SCHEMA',
                     definitions_schema.PARENT_QUEUE_SCHEMA + '\nINVALID SQL;\n')
        with pytest.raises(sqlite3.OperationalError):
            await c.connect()
    with sqlite3.connect(path) as db:
        assert db.execute('PRAGMA user_version').fetchone() == (5,)
        cols = {row[1] for row in db.execute('PRAGMA table_info(definition_task_queue)')}
        assert cols.isdisjoint({'bound_parent', 'bound_route'})
        assert db.execute('PRAGMA integrity_check').fetchone() == ('ok',)
    await c.connect()
    assert (await claim(c, 'older'))[0]['task_id'] == tid


async def test_dispatched_task_keeps_affinity_across_revisions_and_continuations(c, phone):
    from test_hands_controller import EPOCH, finish

    profile = await c.save_definition(definitions.CreateDefinition(name='Researcher'), key())
    path = '/v1/hands/definitions/' + profile['id'] + '/tasks'
    body = {'brief': 'Review the draft', 'owner_binding': {
        'session': 'prior', 'chat': 'original', 'platform': 'companion', 'source_hash': 'a' * 64}}
    response = await phone.post(path, json=body, headers={'Idempotency-Key': key()})
    assert response.status_code == 200
    tid = response.json()['id']
    row, = await claim(c, 'prior')

    def request(item, sid='prior', platform='companion', chat='original'):
        return wire.PlanRequest(parent_session=sid, turn=key(), origin='own',
            origin_ref={'chat': chat, 'platform': platform, 'message_id': key()}, tasks=[item])

    first = {'continue': tid, 'goal': row['brief'], 'queue_claim': row['claim_token']}
    plan, = (await c.plan(request(first), key()))['plans']
    hid = plan['hand_id']
    bind = definitions.QueueBind(task_id=tid, hand_id=hid, claim_token=row['claim_token'])
    assert (await c.bind_definition_claim(bind, key()))['bound']
    await c.dispatched(hid, wire.DispatchedRequest(
        epoch=EPOCH, delegation_id=hid, lease_token=plan['lease_token']), key())
    await c.bind(hid, wire.BindRequest(epoch=EPOCH, executor_ref=hid, child_session='first-child'), key())
    await finish(c, plan)
    before = await c.obligation((await c.get_task(tid))['obligation_id'])
    await c.revise(tid, wire.ReviseRequest(goal='Check revised draft'), key())
    after = await c.obligation((await c.get_task(tid))['obligation_id'])
    assert before['id'] != after['id']
    assert before['owner_ref']['chat'] == 'original'
    assert after['owner_ref'] == before['owner_ref']
    await c.close()
    await c.connect()
    for reference in [tid, hid]:
        follow = {'continue': reference, 'goal': 'Check revised draft'}
        for change in [{'sid': 'newer'}, {'platform': 'other'}, {'chat': 'different'}]:
            with pytest.raises(HTTPException, match='definition_claim_invalid') as error:
                await c.plan(request(follow, **change), key())
            assert error.value.status_code == 409
    assert len(await c.all('SELECT id FROM hands WHERE task_id=?', (tid,))) == 1
    next_plan, = (await c.plan(request(follow), key()))['plans']
    assert next_plan['admit'] == 'start'
    saved = await c.get_hand(next_plan['hand_id'])
    assert saved['parent_session'] == 'prior' and saved['intent_version'] == 2
