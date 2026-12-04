-- =============================================================================
-- Horizon – initial schema
-- Run in: Supabase dashboard → SQL Editor, or `supabase db push`
-- Never use the service role key to bypass these policies.
-- Safe to re-run: DROP IF EXISTS guards on all policies and triggers.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- Trigger function: keep updated_at current on every UPDATE
-- set search_path = '' prevents search_path injection inside the function.
-- ---------------------------------------------------------------------------
create or replace function public.set_updated_at()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;


-- ---------------------------------------------------------------------------
-- households
-- One row per user. profile is the full HouseholdProfile JSON blob.
-- ---------------------------------------------------------------------------
create table if not exists public.households (
    id          uuid        primary key default gen_random_uuid(),
    user_id     uuid        not null references auth.users (id) on delete cascade,
    profile     jsonb       not null default '{}'::jsonb,
    updated_at  timestamptz not null default now(),
    unique (user_id)        -- one household per user
);

alter table public.households enable row level security;

drop policy if exists "own rows" on public.households;
drop policy if exists "own rows – select" on public.households;
create policy "own rows – select"
    on public.households
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

drop trigger if exists households_updated_at on public.households;
create trigger households_updated_at
    before update on public.households
    for each row execute function public.set_updated_at();

revoke all on public.households from anon, authenticated;
grant select on public.households to authenticated;


-- ---------------------------------------------------------------------------
-- profile_changes
-- Append-only. horizon_writer owns all writes; authenticated has SELECT only.
-- ---------------------------------------------------------------------------
create table if not exists public.profile_changes (
    id           uuid        primary key default gen_random_uuid(),
    user_id      uuid        not null references auth.users (id) on delete cascade,
    created_at   timestamptz not null default now(),
    source       text        not null check (source in ('intake', 'chat')),
    field        text        not null,
    old_value    text,
    new_value    text,
    confirmed_at timestamptz
);

alter table public.profile_changes enable row level security;

-- Drop insert policy if it exists from an earlier migration run.
drop policy if exists "own rows – insert" on public.profile_changes;

drop policy if exists "own rows – select" on public.profile_changes;
create policy "own rows – select"
    on public.profile_changes
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

revoke all on public.profile_changes from anon, authenticated;
grant select on public.profile_changes to authenticated;

create index if not exists profile_changes_user_id_idx on public.profile_changes (user_id);


-- ---------------------------------------------------------------------------
-- audit_log
-- Append-only. horizon_writer owns all writes; authenticated has SELECT only.
-- ---------------------------------------------------------------------------
create table if not exists public.audit_log (
    id                   uuid        primary key default gen_random_uuid(),
    user_id              uuid        not null references auth.users (id) on delete cascade,
    thread_id            text,
    created_at           timestamptz not null default now(),
    question             text,
    guardrail_result     text,
    tools_called         jsonb,       -- [{name, inputs, outputs}, ...]
    compliance_decision  text,
    compliance_feedback  text,
    retries              int         not null default 0,
    final_answer         text,
    seed                 int,
    assumptions_version  text,
    model                text,
    langfuse_trace_id    text
);

alter table public.audit_log enable row level security;

-- Drop insert policy if it exists from an earlier migration run.
drop policy if exists "own rows – insert" on public.audit_log;

drop policy if exists "own rows – select" on public.audit_log;
create policy "own rows – select"
    on public.audit_log
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

revoke all on public.audit_log from anon, authenticated;
grant select on public.audit_log to authenticated;

create index if not exists audit_log_user_id_idx on public.audit_log (user_id);


-- ---------------------------------------------------------------------------
-- messages
-- Chat history. NOT using LangGraph's Postgres checkpointer — it bypasses
-- RLS. We store messages here and load them into graph state ourselves.
-- Append-only. horizon_writer owns all writes; authenticated has SELECT only.
-- ---------------------------------------------------------------------------
create table if not exists public.messages (
    id          uuid        primary key default gen_random_uuid(),
    thread_id   text        not null,
    user_id     uuid        not null references auth.users (id) on delete cascade,
    role        text        not null check (role in ('user', 'assistant')),
    content     text        not null,
    created_at  timestamptz not null default now()
);

alter table public.messages enable row level security;

-- Drop insert policy if it exists from an earlier migration run.
drop policy if exists "own rows – insert" on public.messages;

drop policy if exists "own rows – select" on public.messages;
create policy "own rows – select"
    on public.messages
    for select
    to authenticated
    using ((select auth.uid()) = user_id);

revoke all on public.messages from anon, authenticated;
grant select on public.messages to authenticated;

create index if not exists messages_user_id_idx  on public.messages (user_id);
create index if not exists messages_thread_id_idx on public.messages (thread_id);


-- ---------------------------------------------------------------------------
-- horizon_writer: minimal-privilege server-side role for profile saves.
--
-- households      INSERT, UPDATE; column-level SELECT on user_id (for ON CONFLICT).
--                 No DELETE, no SELECT on profile.
-- profile_changes INSERT only.
-- audit_log       INSERT only.
-- messages        INSERT only.
-- RLS policies use (true); the caller is trusted server-side code that
-- always passes user_id from the auth session, never from user input.
--
-- To activate, run this once in the Supabase SQL Editor (never commit passwords):
--   alter role horizon_writer with login password '<secret>';
-- Then add to .env:
--   HORIZON_WRITER_DSN=postgresql://horizon_writer:<pw>@<host>:5432/postgres
-- ---------------------------------------------------------------------------
do $$
begin
  if not exists (select from pg_roles where rolname = 'horizon_writer') then
    create role horizon_writer nologin;
  end if;
end
$$;

-- households
revoke all on public.households from horizon_writer;
grant insert, update on public.households to horizon_writer;
grant select (user_id) on public.households to horizon_writer;

drop policy if exists "writer – insert" on public.households;
create policy "writer – insert"
    on public.households
    for insert
    to horizon_writer
    with check (true);

drop policy if exists "writer – update" on public.households;
create policy "writer – update"
    on public.households
    for update
    to horizon_writer
    using (true)
    with check (true);

drop policy if exists "writer – select" on public.households;
create policy "writer – select"
    on public.households
    for select
    to horizon_writer
    using (true);

-- profile_changes: insert only
revoke all on public.profile_changes from horizon_writer;
grant insert on public.profile_changes to horizon_writer;

drop policy if exists "writer – insert" on public.profile_changes;
create policy "writer – insert"
    on public.profile_changes
    for insert
    to horizon_writer
    with check (true);

-- audit_log: insert only
revoke all on public.audit_log from horizon_writer;
grant insert on public.audit_log to horizon_writer;

drop policy if exists "writer – insert" on public.audit_log;
create policy "writer – insert"
    on public.audit_log
    for insert
    to horizon_writer
    with check (true);

-- messages: insert only
revoke all on public.messages from horizon_writer;
grant insert on public.messages to horizon_writer;

drop policy if exists "writer – insert" on public.messages;
create policy "writer – insert"
    on public.messages
    for insert
    to horizon_writer
    with check (true);
