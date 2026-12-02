-- CBB Hype accounts: one settings row per account.
-- Paste this into Supabase > SQL Editor > New query, then click Run.
create table if not exists public.user_settings (
  user_id    uuid primary key references auth.users on delete cascade,
  settings   jsonb not null default '{}'::jsonb,
  updated_at timestamptz not null default now()
);
alter table public.user_settings enable row level security;
-- A signed-in person can only see and change their own row.
drop policy if exists "read own settings" on public.user_settings;
drop policy if exists "add own settings" on public.user_settings;
drop policy if exists "change own settings" on public.user_settings;
create policy "read own settings"   on public.user_settings for select using (auth.uid() = user_id);
create policy "add own settings"    on public.user_settings for insert with check (auth.uid() = user_id);
create policy "change own settings" on public.user_settings for update using (auth.uid() = user_id) with check (auth.uid() = user_id);
-- Signed-in users can use the table (the policies above still limit them to their own row).
grant select, insert, update on public.user_settings to authenticated;
