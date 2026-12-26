-- Keep the spatial index right if someone edits the file later. From the GeoPackage standard
-- (extension F.3); the ST_ functions come from whichever program is editing.

CREATE TRIGGER rtree_vga_results_geom_insert AFTER INSERT ON vga_results
    WHEN (new.geom NOT NULL AND NOT ST_IsEmpty(NEW.geom))
BEGIN
    INSERT OR REPLACE INTO rtree_vga_results_geom VALUES (
        NEW.fid, ST_MinX(NEW.geom), ST_MaxX(NEW.geom), ST_MinY(NEW.geom), ST_MaxY(NEW.geom)
    );
END;
CREATE TRIGGER rtree_vga_results_geom_update1 AFTER UPDATE OF geom ON vga_results
    WHEN OLD.fid = NEW.fid AND (NEW.geom NOTNULL AND NOT ST_IsEmpty(NEW.geom))
BEGIN
    INSERT OR REPLACE INTO rtree_vga_results_geom VALUES (
        NEW.fid, ST_MinX(NEW.geom), ST_MaxX(NEW.geom), ST_MinY(NEW.geom), ST_MaxY(NEW.geom)
    );
END;
CREATE TRIGGER rtree_vga_results_geom_update2 AFTER UPDATE OF geom ON vga_results
    WHEN OLD.fid = NEW.fid AND (NEW.geom ISNULL OR ST_IsEmpty(NEW.geom))
BEGIN
    DELETE FROM rtree_vga_results_geom WHERE id = OLD.fid;
END;
CREATE TRIGGER rtree_vga_results_geom_update3 AFTER UPDATE ON vga_results
    WHEN OLD.fid != NEW.fid AND (NEW.geom NOTNULL AND NOT ST_IsEmpty(NEW.geom))
BEGIN
    DELETE FROM rtree_vga_results_geom WHERE id = OLD.fid;
    INSERT OR REPLACE INTO rtree_vga_results_geom VALUES (
        NEW.fid, ST_MinX(NEW.geom), ST_MaxX(NEW.geom), ST_MinY(NEW.geom), ST_MaxY(NEW.geom)
    );
END;
CREATE TRIGGER rtree_vga_results_geom_update4 AFTER UPDATE ON vga_results
    WHEN OLD.fid != NEW.fid AND (NEW.geom ISNULL OR ST_IsEmpty(NEW.geom))
BEGIN
    DELETE FROM rtree_vga_results_geom WHERE id IN (OLD.fid, NEW.fid);
END;
CREATE TRIGGER rtree_vga_results_geom_delete AFTER DELETE ON vga_results
    WHEN old.geom NOT NULL
BEGIN
    DELETE FROM rtree_vga_results_geom WHERE id = OLD.fid;
END;
