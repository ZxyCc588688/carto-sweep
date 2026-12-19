"""Exercise the transport guard and an invalid model response entirely offline."""
import sys
from pathlib import Path
from unittest.mock import patch
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import llm_planner as planner
from osm_loader import load_osm_tile

with patch.dict('os.environ',{'CARTO_ALLOW_NETWORK':'0'},clear=True), patch('urllib.request.build_opener') as network:
    try:
        planner._load_deepseek_key()
    except RuntimeError:
        pass
    else:
        raise AssertionError('Network gate did not block access')
    scene = load_osm_tile(str(root/'data/cn_shanghai_laoximen.json'))
    with patch.object(planner,'_load_deepseek_key',return_value='offline'), patch.object(
        planner,'_call_deepseek_json',return_value=({'action_id':-1},{},0,{'raw_content':'{}','model':'mock','request_id':'mock','timestamp_utc':'offline'})):
        result = planner.run_v21_constrained_deepseek(scene,max_rounds=1)
        assert result.rejected_schema_oob==1 and result.new_topo_violations==0
    network.assert_not_called()
print('PASS network disabled and invalid selection rejected')
