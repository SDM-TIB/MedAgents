pragma page_size=8192;
pragma journal_mode=off;
pragma synchronous=off;
pragma foreign_keys=on;
pragma temp_store=file;
pragma cache_size=-150000;
create table metadata(key text primary key, value_json text not null) without rowid;
create table page(
 page_id text primary key, doc_id text not null, family_id text not null, lang text not null,
 page_num int not null, printed_page text, source_sha256 text, source_page_num int, source_page_id text,
 image_sha256 text not null, image_relpath text not null, width_px int, height_px int,
 body_sha256 text not null, empty int not null, section_path_json text not null,
 unique(doc_id,page_num)
) without rowid;
create index images on page(image_sha256);
create table figure(
 figure_id text primary key, page_id text not null references page, figure_on_page int, crop_sha256 text,
 crop_box_px_json text, crop_status text, kind text, caption_origin text, caption_source_page int, caption_model text,
 reading_status text, confirmed int,
 unique(page_id,figure_on_page)
) without rowid;
create table unit(
 uid integer primary key, page_id text not null references page,
 channel text not null check(channel in ('ocr','table','editor','caption','lettering')),
 block_id text, block_num int, block_type text, page_start int, figure_id text references figure,
 region_num int, box_px_json text not null, box_per_mille_json text, figure_refs_json text, raw_text text not null,
 model_text text not null, windows_json text not null,
 check((channel in ('caption','lettering'))=(figure_id is not null)),
 check((channel='lettering')=(region_num is not null)),
 check((channel in ('ocr','table','editor'))=(page_start is not null))
);
create index page_units on unit(page_id,channel);
create index figure_units on unit(figure_id);
create table alias(
 id integer primary key, name text not null, cuis text not null, active text not null, truncated int not null
);
create table term(
 tid integer primary key, surface text not null unique, truncated int not null,
 reason text not null, cui text, alias_id integer references alias, score real, margin real,
 check((reason in ('exact','semantic'))=(cui is not null)),check((cui is not null)=(alias_id is not null))
);
create index concepts on term(cui) where cui is not null;
create table candidate(
 tid int not null references term, rank int not null check(rank between 1 and 32), alias_id int not null references alias,
 score real not null, primary key(tid,rank)
) without rowid;
create table mention(
 mid integer primary key, uid int not null references unit, tid int not null references term,
 start int not null, end int not null, raw_start int not null, raw_end int not null,
 labels_json text not null, windows_json text not null,
 check(start>=0 and end>start and raw_start>=0 and raw_end>raw_start),
 unique(uid,start,end)
);
create index by_term on mention(tid);
create table posting(
 cui text not null, image_sha256 text not null,
 ocr int not null, "table" int not null, editor int not null, caption int not null, lettering int not null,
 printed int not null, recovered int not null, generated int not null, exact int not null, semantic int not null,
 primary key(cui,image_sha256)
) without rowid;
create index by_image on posting(image_sha256,cui);
create view links as
 select m.mid,m.tid,m.uid,t.cui,t.reason,t.alias_id,t.score,t.margin,t.surface,
 p.page_id,p.doc_id,p.family_id,p.image_sha256,p.page_num,p.printed_page,p.lang,
 u.channel,u.block_type,u.block_id,u.block_num,u.figure_id,f.crop_sha256,f.caption_origin,
 f.caption_source_page,u.region_num,u.box_px_json,u.box_per_mille_json,u.figure_refs_json,
 m.start,m.end,m.raw_start,m.raw_end,u.page_start+m.raw_start as page_start,u.page_start+m.raw_end as page_end,
 substr(u.model_text,m.start+1,m.end-m.start) as matched_text,
 substr(u.raw_text,m.raw_start+1,m.raw_end-m.raw_start) as raw_text,m.labels_json
 from mention m join unit u using(uid) join page p on p.page_id=u.page_id
 join term t on t.tid=m.tid left join figure f on f.figure_id=u.figure_id;
create view page_concepts as
 select distinct u.page_id,t.cui
 from mention m join unit u using(uid) join term t using(tid) where t.cui is not null;
create view image_concepts as select image_sha256,cui from posting;
create view primary_text_concepts as select image_sha256,cui from posting where ocr or "table" or editor;
create view match_candidates as
 select c.tid,t.surface,c.rank,c.score,a.id as alias_id,a.name,a.cuis,a.active,a.truncated
 from candidate c join alias a on a.id=c.alias_id join term t on t.tid=c.tid;
create table cell(
 uid int not null references unit,row_ordinal int not null,cell_ordinal int not null,tag text not null,
 raw_start int not null,raw_end int not null,table_ordinal int not null,depth int not null,primary key (uid,row_ordinal,cell_ordinal)
) without rowid;
create view table_mentions as
 select m.mid,m.uid,c.table_ordinal,c.depth,c.row_ordinal,c.cell_ordinal,c.tag,c.raw_start as cell_start,c.raw_end as cell_end
 from mention m join cell c on m.uid=c.uid and m.raw_start>=c.raw_start and m.raw_end<=c.raw_end
 where not exists (select 1 from cell child where child.uid=c.uid and child.depth>c.depth
   and child.raw_start<=m.raw_start and child.raw_end>=m.raw_end);
create table alias_cui(
 alias_id int not null references alias,cui text not null,active int not null check(active in (0,1)),
 primary key(alias_id,cui)
) without rowid;
create index by_cui on alias_cui(cui,alias_id);
create index by_alias on candidate(alias_id,tid,rank);
create view candidate_concepts as
 select c.tid,c.rank,c.score,c.alias_id,x.cui,x.active
 from candidate c join alias_cui x on x.alias_id=c.alias_id;
create view ambiguous_exact as
 select t.tid,t.surface,a.id as alias_id,x.cui
 from term t join candidate c on c.tid=t.tid join alias a on a.id=c.alias_id
 join alias_cui x on x.alias_id=a.id
 where t.reason='ambiguous_exact' and t.surface=a.name and x.active=1;
create table table_location(
 mid integer primary key references mention, part text not null check(part in ('cell','caption','before','after','other','boundary')),
 table_ordinal int,depth int,row_ordinal int,cell_ordinal int,tag text,
 check ((part='cell')=(cell_ordinal is not null))
);
